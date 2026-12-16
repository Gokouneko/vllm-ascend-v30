# SPDX-License-Identifier: Apache-2.0
"""Validate the actual decoder layout before a dynamic append-PCP exchange."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import accumulate

import torch


@dataclass(frozen=True)
class MixedLayout:
    pages: torch.Tensor  # Only the append request, in logical order including its prefix.
    slots: torch.Tensor  # All scheduled tokens in the runner's original order.
    table: torch.Tensor
    lengths: list[int]


def _require(condition, message):
    if not condition:
        raise RuntimeError(message)


def _read_layout(md, queries, lengths, block):
    """Coalesce the table and slots into one device read for each distinct metadata object."""
    table, slots = md.block_tables, md.slot_mapping
    _require(isinstance(table, torch.Tensor) and isinstance(slots, torch.Tensor), "Missing KV table or slots")
    slots = slots.reshape(-1)
    _require(
        table.ndim == 2
        and table.shape[0] >= len(queries)
        and table.shape[1] * block >= max(lengths)
        and table.device == slots.device
        and table.dtype in (torch.int32, torch.int64)
        and slots.dtype in (torch.int32, torch.int64)
        and len(slots) == sum(queries),
        f"Invalid block table {tuple(table.shape)} or slots {tuple(slots.shape)} for {queries}",
    )
    # Some runners retain reserved table rows. Only active requests have query boundaries.
    if table.shape[0] > len(queries):
        table = table[: len(queries)]
    width = table.shape[1]
    raw = torch.cat((table.flatten(), slots)).cpu().tolist()
    rows, expected = [], []
    used, written = set(), set()
    for i, (count, length) in enumerate(zip(queries, lengths)):
        start = i * width
        row = raw[start : start + (length + block - 1) // block]
        _require(min(row) > 0 and len(set(row)) == len(row), "Missing or aliased physical KV page")
        first = length - count
        # Full prefix blocks can be shared. No page receiving a write may be visible to another request.
        targets = row[first // block :]
        _require(not written.intersection(row) and not used.intersection(targets), "Shared writable KV page")
        written.update(targets)
        used.update(row)
        expected.extend(row[p // block] * block + p % block for p in range(first, length))
        rows.append(row)
    _require(raw[table.numel() :] == expected, "Slot mapping disagrees with logical token positions")
    return rows, slots.contiguous(), table


def _check(metadata, layers, cfg, queries, end):
    _require(isinstance(metadata, dict) and len(layers) == cfg.layers > 0, "Missing layer metadata or cache")
    seen = set()
    result = None
    query_ends = list(accumulate(queries))
    for layer in layers:
        pair = layer.kv_cache
        _require(
            len(pair) == 2
            and pair[0].shape == pair[1].shape
            and all(
                t.shape[1:] == (cfg.block, cfg.kv_heads, cfg.dim)
                and t.dtype == torch.bfloat16
                and t.device == pair[0].device
                for t in pair
            ),
            "Expected BF16 block-token-head-dim K/V caches",
        )
        md = metadata.get(layer.layer_name)
        _require(md is not None, "Missing attention metadata")
        if id(md) not in seen:
            _require(md.seq_lens_list is not None and md.actual_seq_lengths_q is not None, "Missing sequence lengths")
            lengths = list(md.seq_lens_list)
            _require(
                md.causal
                and not getattr(md, "uses_pcp_sharded_layout", False)
                and md.num_actual_tokens == query_ends[-1]
                and list(md.actual_seq_lengths_q) == query_ends
                and len(lengths) == len(queries)
                and lengths[-1] == end
                and min(lengths) > 0,
                f"Expected causal decode-first query ends {query_ends} and exact final KV length {end}, "
                f"got {md.actual_seq_lengths_q} with KV lengths {lengths} and {md.num_actual_tokens} tokens",
            )
            rows, slots, table = _read_layout(md, queries, lengths, cfg.block)
            if result is None:
                # The next step can overwrite the runner's table while the helper retains the prefix.
                pages = table[-1, : len(rows[-1])].to(dtype=torch.long, copy=True)
                result = MixedLayout(pages, slots, table, lengths)
                physical = rows
                highest = max(map(max, rows))
            else:
                _require(
                    rows == physical
                    and lengths == result.lengths
                    and slots.device == result.slots.device
                    and slots.dtype == result.slots.dtype,
                    "Layer KV layouts differ",
                )
            seen.add(id(md))
        _require(
            highest < pair[0].shape[0] and pair[0].device == result.table.device,
            "KV page outside cache or on wrong device",
        )
    return result


def check_prime(metadata, layers, cfg) -> torch.Tensor:
    """The final single-token decode fills the last slot of the warm prefix."""
    return _check(metadata, layers, cfg, [1], cfg.prefix).pages


def check_mixed(metadata, layers, ids, positions, suffix_ids, background, cfg) -> MixedLayout:
    """Require one token per background request followed by the entire target append."""
    size = 2 * cfg.half
    _require(background > 0 and len(suffix_ids) == size, "Expected active decodes and a complete suffix")
    layout = _check(metadata, layers, cfg, [1] * background + [size], cfg.end)
    _require(
        ids.shape == positions.shape == (background + size,)
        and ids.device == positions.device == layout.table.device
        and ids.dtype in (torch.int32, torch.int64)
        and positions.dtype in (torch.int32, torch.int64),
        "Invalid mixed token or position layout",
    )
    suffix = suffix_ids.tolist() if isinstance(suffix_ids, torch.Tensor) else list(suffix_ids)
    expected = [length - 1 for length in layout.lengths[:-1]] + list(range(cfg.prefix, cfg.end))
    _require(
        torch.cat((positions.long(), ids[background:].long())).cpu().tolist() == expected + suffix,
        "Mixed decode positions or append tokens disagree with the request",
    )
    return layout
