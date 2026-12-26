# SPDX-License-Identifier: Apache-2.0
"""One contiguous append shard per logical rank, with decoding and sampling on rank zero."""

from __future__ import annotations

import torch

from .execution import MixedForward, _attention


class _GroupLayers(MixedForward):
    """Reuse MixedForward.installed for per-instance hooks and complete layer checks."""

    def __init__(self, transfer, cfg, width, rank, peers, attention):
        if type(width) is not int or width not in (2, 4, 8):
            raise ValueError("Expected a group of 2, 4 or 8 ranks")
        tokens = 2 * cfg.half
        if cfg.block <= 0 or cfg.prefix < 0 or cfg.prefix % cfg.block or tokens <= 0 or tokens % (width * cfg.block):
            raise ValueError("Expected a block-aligned prefix and equal block-aligned shards")
        self.cfg = cfg
        self.transfer = transfer
        self.width = width
        self.rank = rank
        self.peers = peers
        self.shard = tokens // width
        self.rows = peers + self.shard
        self.attention = attention
        self.counts = []

    def _layer(self, index, layer, query, key, value):
        cfg = self.cfg
        if index != len(self.counts) or any(
            x.shape[0] != self.rows or x.dtype != torch.bfloat16 for x in (query, key, value)
        ):
            raise RuntimeError("Unexpected PCP layer order, dtype or physical row count")
        self.counts.append(self.rows)
        q = query.reshape(self.rows, -1, cfg.dim)
        if q.shape[1] % cfg.kv_heads:
            raise RuntimeError("Incompatible GQA head count")
        local = [x.reshape(self.rows, cfg.kv_heads, cfg.dim) for x in (key, value)]
        payload = torch.stack([x[self.peers :] for x in local])
        exchange = getattr(self.transfer, "exchange_layer", None)
        if exchange is not None:
            shards = exchange(index, self.rank, payload)
            if len(shards) != self.width:
                raise RuntimeError("Incomplete PCP layer exchange")
        else:
            shards = []
            for src in range(self.width):
                part = self.transfer(src, cfg.shape(self.shard), payload if src == self.rank else None)
                if self.rank == 0 or src <= self.rank:
                    shards.append(part)
        cache = self._cache(index, layer, local, shards)
        return self.attention(q, cache, self.table, self.lengths, self.q_ends, layer.impl.scale, cfg)

    def _finish(self, hidden):
        cfg = self.cfg
        if hidden.shape != (self.rows, cfg.hidden) or hidden.dtype != torch.bfloat16:
            raise RuntimeError("Invalid local PCP hidden states")
        src = self.width - 1
        last = self.transfer(src, (1, cfg.hidden), hidden[-1:].contiguous() if self.rank == src else None)
        if last.shape != (1, cfg.hidden) or last.dtype != torch.bfloat16:
            raise RuntimeError("Invalid final PCP hidden state")
        return last


class GroupForward(_GroupLayers):
    """Keep the scheduler's full slot mapping and logical sampled rows on the owner."""

    def __init__(self, layout, transfer, cfg, width, attention=_attention):
        super().__init__(transfer, cfg, width, 0, len(layout.lengths) - 1, attention)
        self.layout = layout
        self.table = layout.table.to(torch.int32).contiguous()
        self.q_ends = [*range(1, self.peers + 1), self.rows]
        self.lengths = [*layout.lengths[:-1], cfg.prefix + self.shard]
        self.written = []
        self.completion = None

    def _cache(self, index, layer, local, shards):
        # Local K/V already includes all decode rows followed by shard zero.
        k, v = [torch.cat([x, *(part[i] for part in shards[1:])]) for i, x in enumerate(local)]
        cache = tuple(layer.kv_cache)
        layer.impl.do_kv_cache_update(layer, k, v, cache, self.layout.slots)
        self.written.append((k[self.peers :], v[self.peers :]))
        return cache

    def run(self, layers, original, ids, positions, args, kwargs, update_cos_sin):
        self.transfer(0, (2 * self.cfg.half,), ids[self.peers :].to(torch.int64))
        local_positions = positions[: self.rows]
        try:
            update_cos_sin(local_positions)
            with self.installed(layers):
                hidden = original(ids[: self.rows], local_positions, *args, **kwargs)
        finally:
            update_cos_sin(positions)
        self.completion = self._finish(hidden)
        logical = hidden.new_zeros((len(ids), self.cfg.hidden))
        logical[: self.rows].copy_(hidden)
        logical[-1:].copy_(self.completion)
        return logical


class _HelperForward(_GroupLayers):
    def __init__(self, transfer, cfg, width, rank, prefixes, attention, retain=False):
        super().__init__(transfer, cfg, width, rank, 0, attention)
        if type(rank) is not int or not 1 <= rank < width:
            raise ValueError("Expected a non-owner logical rank within the group")
        if len(prefixes) != cfg.layers or any(
            kv.shape != cfg.shape(cfg.prefix) or kv.dtype != torch.bfloat16 for kv in prefixes
        ):
            raise ValueError("Incomplete or invalid helper prefix")
        self.prefixes = prefixes
        self.retain = retain
        if retain and (not isinstance(prefixes, list) or not hasattr(transfer, "exchange_layer")):
            raise ValueError("Continuing helpers need mutable history and a complete layer exchange")
        self.q_ends = [self.shard]
        self.lengths = [cfg.prefix + (rank + 1) * self.shard]
        self.table = torch.arange(self.lengths[0] // cfg.block, device=prefixes[0].device, dtype=torch.int32).view(
            1, -1
        )

    def _cache(self, index, layer, local, shards):
        cfg = self.cfg
        if not self.retain:
            shards = shards[: self.rank + 1]
        packed = torch.cat([self.prefixes[index], *shards], dim=1)
        if self.retain:
            # Replace one layer at a time, without keeping a second copy of the
            # complete old prefix. Never expose later ranks' keys to attention.
            self.prefixes[index] = packed
            key, value = packed.view(2, -1, cfg.block, cfg.kv_heads, cfg.dim).unbind()
            visible = self.table.shape[1]
            return key[:visible], value[:visible]
        return packed.view(2, -1, cfg.block, cfg.kv_heads, cfg.dim).unbind()


def helper_forward(
    model, transfer, cfg, width, rank, prefixes, update_cos_sin, *, attention=_attention, retain=False, step_hook=None
):
    """Run inside the helper's existing vLLM forward context without writing its native cache."""
    step = _HelperForward(transfer, cfg, width, rank, prefixes, attention, retain)
    if step_hook is not None:
        step_hook(step)
    layers = [block.self_attn.attn for block in model.model.layers]
    if len(layers) != cfg.layers or len({id(layer) for layer in layers}) != cfg.layers:
        raise RuntimeError("Expected distinct Qwen3 attention modules")
    ids = transfer(0, (2 * cfg.half,))
    start = rank * step.shard
    local_ids = ids[start : start + step.shard]
    positions = torch.arange(cfg.prefix + start, cfg.prefix + start + step.shard, device=ids.device, dtype=torch.int64)
    update_cos_sin(positions)
    with step.installed(layers):
        hidden = model(input_ids=local_ids, positions=positions)
    step._finish(hidden)
    return local_ids, step.counts
