# SPDX-License-Identifier: Apache-2.0
"""One mixed decode and append step. The scheduler retains the complete logical sequence."""

from __future__ import annotations

from contextlib import ExitStack, contextmanager

import torch


def _attention(q, kv, table, lengths, q_ends, scale, cfg):
    import torch_npu

    from vllm_ascend.attention.attention_mask import AttentionMaskBuilder

    k, v = (x.view(len(x), cfg.block, cfg.kv_heads * cfg.dim) for x in kv)
    result, _ = torch_npu.npu_fused_infer_attention_score(
        query=q.contiguous(),
        key=k,
        value=v,
        atten_mask=AttentionMaskBuilder(q.device).get_splitfuse_attn_mask(),
        block_table=table,
        input_layout="TND",
        block_size=cfg.block,
        actual_seq_lengths=q_ends,
        actual_seq_lengths_kv=lengths,
        num_key_value_heads=cfg.kv_heads,
        num_heads=q.shape[1],
        scale=scale,
        sparse_mode=3,
    )
    return result.reshape(len(q), -1)


class MixedForward:
    """Keep all one-token decodes on D and transfer only new append K/V for each layer."""

    def __init__(self, layout, transfer, cfg, attention=_attention, *, paired=False):
        self.layout = layout
        self.transfer = transfer
        self.cfg = cfg
        self.attention = attention
        self.paired = paired
        self.peers = len(layout.lengths) - 1
        self.rows = self.peers + cfg.half
        self.q_ends = list(range(1, self.peers + 1))
        self.lengths = layout.lengths[:-1]
        table = layout.table.to(torch.int32)
        if paired:
            if cfg.half <= 0 or cfg.half % (2 * cfg.block):
                raise ValueError("Paired append requires four complete block-aligned quarters")
            quarter = cfg.half // 2
            start = self.peers + quarter
            # Each local span needs a separate right-aligned causal mask over the same paged KV.
            self.q_ends.extend((start, self.rows))
            self.lengths.extend((cfg.prefix + quarter, cfg.end))
            table = torch.cat((table, table[-1:]))
        else:
            start = self.rows
            self.q_ends.append(self.rows)
            self.lengths.append(cfg.middle)
        self.helper = slice(start, start + cfg.half)
        self.table = table.contiguous()
        self.completion = None
        self.written = []
        self.counts = []

    def _owner_rows(self, x):
        if self.paired:
            return torch.cat((x[: self.helper.start], x[self.helper.stop :]))
        return x[: self.rows]

    def _layer(self, index, layer, query, key, value):
        cfg = self.cfg
        if index != len(self.counts) or any(
            x.shape[0] != self.rows or x.dtype != torch.bfloat16 for x in (query, key, value)
        ):
            raise RuntimeError("Mixed PCP layer order, dtype or physical row count changed")
        self.counts.append(len(query))
        q = query.reshape(self.rows, -1, cfg.dim)
        local = [x.reshape(self.rows, cfg.kv_heads, cfg.dim) for x in (key, value)]
        # Decode rows never cross the link. The helper already holds the request's immutable prefix.
        self.transfer(0, cfg.shape(cfg.half), torch.stack([x[self.peers :] for x in local]))
        remote = self.transfer(1, cfg.shape(cfg.half))
        # Recover the scheduler's token order before writing through the original slot mapping.
        if self.paired:
            start = self.helper.start
            k, v = [torch.cat((x[:start], y, x[start:])) for x, y in zip(local, remote)]
        else:
            k, v = [torch.cat((x, y)) for x, y in zip(local, remote)]
        cache = tuple(layer.kv_cache)
        layer.impl.do_kv_cache_update(layer, k, v, cache, self.layout.slots)
        self.written.append((k[self.peers :], v[self.peers :]))
        return self.attention(q, cache, self.table, self.lengths, self.q_ends, layer.impl.scale, cfg)

    @contextmanager
    def installed(self, layers):
        with ExitStack() as stack:
            for index, layer in enumerate(layers):

                def forward(query, key, value, *, index=index, layer=layer):
                    return self._layer(index, layer, query, key, value)

                if "forward" in vars(layer):
                    stack.callback(setattr, layer, "forward", layer.forward)
                else:
                    stack.callback(delattr, layer, "forward")
                layer.forward = forward
            yield
        if self.counts != [self.rows] * self.cfg.layers:
            raise RuntimeError("Incomplete mixed forward")

    def run(self, layers, original, ids, positions, args, kwargs, update_cos_sin):
        cfg = self.cfg
        self.transfer(0, (cfg.half,), ids[self.helper].to(torch.int64))
        local_positions = self._owner_rows(positions)
        try:
            update_cos_sin(local_positions)
            with self.installed(layers):
                local = original(self._owner_rows(ids), local_positions, *args, **kwargs)
        finally:
            update_cos_sin(positions)
        last = self.transfer(1, (1, cfg.hidden))
        if (
            local.shape != (self.rows, cfg.hidden)
            or local.dtype != torch.bfloat16
            or last.shape != (1, cfg.hidden)
            or last.dtype != local.dtype
        ):
            raise RuntimeError("Invalid decoder or helper hidden states")
        # Both layouts keep the same completion message. The caller checks it alongside sampled rows.
        self.completion = last
        logical = local.new_zeros((len(ids), cfg.hidden))
        logical[: self.helper.start].copy_(local[: self.helper.start])
        if self.paired:
            # D owns the final quarter, including the row used for the append's first token.
            logical[self.helper.stop :].copy_(local[self.helper.start :])
        else:
            logical[-1:].copy_(last)
        return logical


def verify_append(layers, pages, written, cfg):
    """Read the completed append from physical pages after the measured streams drain."""
    if len(written) != len(layers) or len(layers) != cfg.layers:
        raise RuntimeError("Missing append K/V for verification")
    blocks = pages[cfg.prefix // cfg.block :]
    for i, (layer, pair) in enumerate(zip(layers, written)):
        if len(pair) != 2 or len(layer.kv_cache) != 2:
            raise RuntimeError("Missing K or V during readback")
        for pool, expected in zip(layer.kv_cache, pair):
            stored = pool.index_select(0, blocks).flatten(0, 1)
            if not torch.equal(stored, expected):
                raise RuntimeError(f"Layer {i} append KV readback mismatch")


def verify_append_batched(layers, pages, written, cfg):
    """Compare every appended K and V on device and read all verdicts in one host transfer."""
    if len(written) != len(layers) or len(layers) != cfg.layers or not layers:
        raise RuntimeError("Missing append K/V for verification")
    blocks = pages[cfg.prefix // cfg.block :]
    matches = []
    for i, (layer, pair) in enumerate(zip(layers, written)):
        if len(pair) != 2 or len(layer.kv_cache) != 2:
            raise RuntimeError("Missing K or V during readback")
        for pool, expected in zip(layer.kv_cache, pair):
            if pool.device != blocks.device or pool.device != expected.device or pool.dtype != expected.dtype:
                raise RuntimeError(f"Layer {i} append KV readback device or dtype mismatch")
            stored = pool.index_select(0, blocks).flatten(0, 1)
            # Elementwise equality permits broadcasting. An incomplete append must fail even for repeated rows.
            if stored.shape != expected.shape:
                raise RuntimeError(f"Layer {i} append KV readback shape mismatch")
            matches.append(torch.eq(stored, expected).all())
    for index, match in enumerate(torch.stack(matches).cpu().tolist()):
        if not match:
            raise RuntimeError(f"Layer {index // 2} append KV readback mismatch")
