# SPDX-License-Identifier: Apache-2.0
"""Pack an immutable prefix in layer, K/V and logical token order."""

from __future__ import annotations

import torch


def _page_count(cfg):
    if cfg.block <= 0 or cfg.prefix <= 0 or cfg.prefix % cfg.block:
        raise ValueError("Expected a positive, block-aligned prefix")
    return cfg.prefix // cfg.block


def page_runs(pages: torch.Tensor, cfg) -> tuple[tuple[int, int], ...]:
    """Read the page table once. Merge only consecutive physical pages in logical order."""
    if (
        not isinstance(pages, torch.Tensor)
        or pages.ndim != 1
        or pages.dtype not in (torch.int32, torch.int64)
        or pages.numel() != _page_count(cfg)
    ):
        raise ValueError("Expected one integer page ID per prefix block")
    ids = pages.cpu().tolist()
    if min(ids) <= 0 or len(set(ids)) != len(ids):
        raise ValueError("Expected distinct positive prefix page IDs")
    runs = []
    start, count = ids[0], 1
    for page in ids[1:]:
        if page == start + count:
            count += 1
        else:
            runs.append((start, count))
            start, count = page, 1
    runs.append((start, count))
    return tuple(runs)


def pack_prefix(layers, runs: tuple[tuple[int, int], ...], cfg) -> torch.Tensor:
    """Concatenate views directly into a standalone BF16 buffer for one broadcast."""
    if len(layers) not in (1, 4):
        raise ValueError("Expected one or four prefix layers")
    if any(type(start) is not int or type(count) is not int or start <= 0 or count <= 0 for start, count in runs):
        raise ValueError("Invalid prefix page run")
    blocks = _page_count(cfg)
    if sum(count for _, count in runs) != blocks:
        raise ValueError("Incomplete prefix page runs")
    if len({page for start, count in runs for page in range(start, start + count)}) != blocks:
        raise ValueError("Overlapping prefix page runs")
    end = max(start + count for start, count in runs)
    views = []
    for layer in layers:
        pair = layer.kv_cache
        if len(pair) != 2:
            raise ValueError("Expected one K/V pair per layer")
        for cache in pair:
            if (
                cache.shape[1:] != (cfg.block, cfg.kv_heads, cfg.dim)
                or cache.dtype != torch.bfloat16
                or end > cache.shape[0]
            ):
                raise ValueError("Invalid BF16 cache or prefix page outside cache")
            views.extend(cache.narrow(0, start, count) for start, count in runs)
    return torch.cat(views, dim=0).contiguous().view(len(layers), *cfg.shape(cfg.prefix))
