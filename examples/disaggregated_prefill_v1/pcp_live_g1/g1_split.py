# SPDX-License-Identifier: Apache-2.0
"""One eager Qwen3 append. Only the attention operation is replaced inside each half forward."""

from __future__ import annotations

from contextlib import ExitStack, contextmanager
from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class Layout:
    # G3 varies half according to the selected suffix. CPU fixtures also scale the other dimensions.
    prefix: int = 8192
    half: int = 2048
    block: int = 128
    layers: int = 28
    kv_heads: int = 8
    dim: int = 128
    hidden: int = 2048

    @property
    def middle(self):
        return self.prefix + self.half

    @property
    def end(self):
        return self.middle + self.half

    def shape(self, length):
        return (2, length, self.kv_heads, self.dim)


G1 = Layout()


@contextmanager
def temporary_method(module, name, fn):
    """Only override this instance and restore its exact binding, including on abort."""
    local = name in vars(module)
    old = getattr(module, name)
    setattr(module, name, fn)
    try:
        yield
    finally:
        if local:
            setattr(module, name, old)
        else:
            delattr(module, name)


def attention_layers(model, layout=G1):
    layers = [layer.self_attn.attn for layer in model.model.layers]
    if len(layers) != layout.layers or len({id(m) for m in layers}) != layout.layers:
        raise RuntimeError("Expected distinct Qwen3 attention modules")
    return layers


def cache_pair(layer, layout=G1):
    pair = layer.kv_cache
    if (
        len(pair) != 2
        or any(
            x.ndim != 4 or x.shape[1:] != (layout.block, layout.kv_heads, layout.dim) or x.dtype != torch.bfloat16
            for x in pair
        )
        or pair[0].shape != pair[1].shape
    ):
        raise RuntimeError("G1 requires separate BF16 K and V in block-token-head-dim layout")
    return pair


def check_pages(metadata, layers, layout=G1):
    """Validate every page before starting H. Logical page order need not be contiguous."""
    prefix_blocks = layout.prefix // layout.block
    total_blocks = layout.end // layout.block
    if not isinstance(metadata, dict) or not layers:
        raise RuntimeError("Expected layer-keyed Ascend metadata for a single request")
    seen = set()
    pages = slots = None
    physical = None
    for layer in layers:
        pair = cache_pair(layer, layout)
        md = metadata[layer.layer_name]
        if id(md) not in seen:
            if (
                md.num_actual_tokens != 2 * layout.half
                or list(md.actual_seq_lengths_q) != [2 * layout.half]
                or list(md.seq_lens_list) != [layout.end]
                or not md.causal
                or getattr(md, "uses_pcp_sharded_layout", False)
            ):
                raise RuntimeError("Expected an unpadded, causal, complete local append")
            ids = md.block_tables[0, :total_blocks]
            current = ids.cpu().tolist()
            # vLLM reserves physical page 0. FIA's private packed view is zero-based.
            if len(set(current)) != total_blocks or min(current) <= 0:
                raise RuntimeError("Missing or aliased physical KV pages")
            if physical is not None and current != physical:
                raise RuntimeError("Layer KV block tables differ")
            actual = md.slot_mapping.reshape(-1)
            expected = [b * layout.block + i for b in current[prefix_blocks:] for i in range(layout.block)]
            if actual.cpu().tolist() != expected:
                raise RuntimeError("Append slot mapping disagrees with the logical block table")
            pages, slots, physical = ids.to(pair[0].device, dtype=torch.long), actual.contiguous(), current
            seen.add(id(md))
        if max(physical) >= pair[0].shape[0]:
            raise RuntimeError("Physical KV page out of bounds")
    return pages, slots


def gather(pair, pages):
    # Index in logical order. A read of a packed block range would cross request boundaries.
    return torch.stack([x.index_select(0, pages).flatten(0, 1) for x in pair])


def paged_attention(query, kv, scale, layout=G1):
    """A single local query group sees the full left context, including all preceding D keys."""
    import torch_npu

    from vllm_ascend.attention.attention_mask import AttentionMaskBuilder

    length = kv.shape[1]
    nblocks = length // layout.block
    table = torch.arange(nblocks, dtype=torch.int32, device=query.device).view(1, -1)
    k, v = kv.view(2, nblocks, layout.block, layout.kv_heads * layout.dim).unbind()
    result, _ = torch_npu.npu_fused_infer_attention_score(
        query=query.contiguous(),
        key=k,
        value=v,
        atten_mask=AttentionMaskBuilder(query.device).get_splitfuse_attn_mask(),
        block_table=table,
        input_layout="TND",
        block_size=layout.block,
        actual_seq_lengths=[layout.half],
        actual_seq_lengths_kv=[length],
        num_key_value_heads=layout.kv_heads,
        num_heads=query.shape[1],
        scale=scale,
        # Right-aligned causal. The first query sees length - half prior tokens plus itself.
        sparse_mode=3,
    )
    return result.reshape(layout.half, -1)


class SplitLayers:
    """Each layer computes QKV locally using native Qwen3 projection, norm and absolute RoPE."""

    def __init__(
        self, transfer, pages=None, layout=G1, attention=paged_attention, observer=None, *, history_length=None
    ):
        self.observer = observer
        self.transfer = transfer
        self.pages = pages  # D has the real prefix pages, H has no scheduler-owned cache.
        self.history_length = layout.middle if history_length is None else history_length
        self.layout = layout
        self.attention = attention
        self.counts = []
        self.staged = []

    def _forward(self, index, layer, query, key, value):
        cfg = self.layout
        if index != len(self.counts) or any(
            t.shape[0] != cfg.half or t.dtype != torch.bfloat16 for t in (query, key, value)
        ):
            raise RuntimeError(f"Unexpected QKV order, dtype or query count in layer {index}")
        self.counts.append(query.shape[0])
        q = query.reshape(cfg.half, -1, cfg.dim)
        if q.shape[1] % cfg.kv_heads:
            raise RuntimeError("Incompatible GQA head count")
        current = torch.stack([x.reshape(cfg.half, cfg.kv_heads, cfg.dim) for x in (key, value)])
        if self.pages is not None:
            prefix = gather(cache_pair(layer, cfg), self.pages[: cfg.prefix // cfg.block])
            history = torch.cat((prefix, current), dim=1)
            self.transfer(0, cfg.shape(cfg.middle), history)
            tail = self.transfer(1, cfg.shape(cfg.half))
            self.staged.append(torch.cat((current, tail), dim=1))
        else:
            history = self.transfer(0, cfg.shape(self.history_length))
            self.transfer(1, cfg.shape(cfg.half), current)
            history = torch.cat((history, current), dim=1)
        # D and H can now execute their attention independently at different KV lengths.
        output = self.attention(q, history, layer.impl.scale, cfg)
        if index == 0 and self.observer is not None:
            self.observer(q, history, output)
        return output

    @contextmanager
    def installed(self, layers):
        with ExitStack() as stack:
            for index, layer in enumerate(layers):

                def forward(query, key, value, *, layer=layer, index=index):
                    return self._forward(index, layer, query, key, value)

                stack.enter_context(temporary_method(layer, "forward", forward))
            yield
            if self.counts != [self.layout.half] * self.layout.layers:
                raise RuntimeError(f"Not all split layers executed: {self.counts}")


def helper_forward(model, ids, positions, transfer, layout=G1, observer=None, *, history_length=None):
    split = SplitLayers(transfer, layout=layout, observer=observer, history_length=history_length)
    with split.installed(attention_layers(model, layout)):
        hidden = model(input_ids=ids, positions=positions)
    if hidden.shape != (layout.half, layout.hidden) or hidden.dtype != torch.bfloat16:
        raise RuntimeError("Invalid helper final hidden state")
    return hidden[-1:].contiguous(), split.counts


def commit(layers, slots, staged, pages, layout=G1):
    """Commit only after both forwards finish. A failed write terminates this isolated run."""
    if (
        len(layers) != layout.layers
        or len(staged) != layout.layers
        or any(kv.shape != layout.shape(2 * layout.half) or kv.dtype != torch.bfloat16 for kv in staged)
    ):
        raise RuntimeError("Incomplete layer set, no KV committed")
    for layer, kv in zip(layers, staged):
        # Explicit update with real D slots. The split bypassed the ordinary vLLM cache writer.
        layer.impl.do_kv_cache_update(layer, kv[0], kv[1], cache_pair(layer, layout), slots)
    for i, (layer, kv) in enumerate(zip(layers, staged)):
        stored = gather(cache_pair(layer, layout), pages[layout.prefix // layout.block :])
        if not torch.equal(stored, kv):
            raise RuntimeError(f"Layer {i} KV readback mismatch, aborting before sampling")
