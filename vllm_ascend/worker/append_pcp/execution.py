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

    def __init__(self, layout, transfer, cfg, attention=_attention):
        self.layout = layout
        self.transfer = transfer
        self.cfg = cfg
        self.attention = attention
        self.peers = len(layout.lengths) - 1
        self.rows = self.peers + cfg.half
        self.q_ends = list(range(1, self.peers + 1)) + [self.rows]
        self.lengths = layout.lengths[:-1] + [cfg.middle]
        self.table = layout.table.to(torch.int32).contiguous()
        self.written = []
        self.counts = []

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
        tail = self.transfer(1, cfg.shape(cfg.half))
        k, v = [torch.cat((x, y)) for x, y in zip(local, tail)]
        # The real slot order is [decode tokens, local append, helper append]. Never reuse the
        # full logical query lengths for attention: D's last query must see only prefix + half.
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
        self.transfer(0, (cfg.half,), ids[self.rows :].to(torch.int64))
        try:
            update_cos_sin(positions[: self.rows])
            with self.installed(layers):
                local = original(ids[: self.rows], positions[: self.rows], *args, **kwargs)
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
        # The sampler below is required to consume exactly the decodes and final append row.
        logical = local.new_zeros((len(ids), cfg.hidden))
        logical[: self.rows].copy_(local)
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
