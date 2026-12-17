# SPDX-License-Identifier: Apache-2.0
"""Compact paired contrasts for a single G3 append length and background count."""

from __future__ import annotations

from bisect import bisect_right
from statistics import median

from g1_verify import require
from g22_metrics import aggregate

_PAIRED = ("bg_append_max_gap_ms", "append_ttft_ms", "bg_tpot_mean_ms", "bg_first32_gap_ms")
_SUMMARY = _PAIRED + (
    "d_mixed_ms",
    "bg_pre_send_gap_ms",
    "bg_peak_minus_pre_ms",
    "bg_first32_minus_pre_ms",
    "bg_tpot_without_peak_ms",
    "bg_peak_excess_ms",
)


def step_timing(background, worker):
    """Join validated local client and D clocks at forward entry. This is a retrospective observation."""
    start = worker["mixed_start_ns"]
    duration = round(worker["mixed_ms"] * 1_000_000)
    end = start + duration
    gaps = []
    merged = overlap = 0
    for row in background:
        chunks = row["chunks"]
        times = [t for t, _ in chunks]
        i = bisect_right(times, start)
        require(0 < i < len(times) and times[-1] >= end, "Background does not span the mixed forward")
        left, right = times[i - 1], times[i]
        merged += int(any(n != 1 for _, n in chunks))
        overlap += int(right < end)
        gaps.append((right - left, row["index"], start - left, right - end))

    result = dict(
        decode_tokens=sum(worker["decode_lengths"]),
        forward_ms=duration / 1e6,
        merged_streams=merged,
        streams_with_arrival_during_forward=overlap,
        max_age_ms=None if merged else max(g[2] for g in gaps) / 1e6,
        longest_covering_gap=None,
    )
    # A previous token can still be in flight. Do not bridge across an arrival, infer
    # individual times inside a merged chunk, or silently drop the ambiguous streams.
    if not (merged or overlap) and duration > 0:
        gap, index, age, tail = max(gaps, key=lambda g: g[0])
        result["longest_covering_gap"] = dict(stream=index, age_ms=age / 1e6, tail_ms=tail / 1e6, itl_ms=gap / 1e6)
    return result


def timing_pairs(records, *, baseline="B1"):
    """Keep observed forward timing separate from peak ITL over the wider append TTFT window."""
    measured = [dict(index=r["index"], pair=r["pair"], mode=r["mode"], **r["timing"]) for r in records[2:]]
    deltas = []
    for left, right in zip(measured[::2], measured[1::2]):
        b, c = (left, right) if left["mode"] == baseline else (right, left)
        gaps = [row["longest_covering_gap"] for row in (b, c)]
        deltas.append(None if None in gaps else gaps[1]["itl_ms"] - gaps[0]["itl_ms"])
    return dict(
        measured=measured,
        valid_pairs=len(deltas) - deltas.count(None),
        itl_deltas_ms=deltas,
        median_delta_ms=median(deltas) if None not in deltas else None,
    )


def _arm_median(runs, mode, field):
    values = [r["metrics"][field] for r in runs if r["mode"] == mode]
    return median(values) if None not in values else None


def _all_lower(summary, keys):
    wins = [summary[key]["c_wins"] for key in keys]
    if None in wins:
        return None
    return all(summary[key]["c_wins"] == summary[key]["valid_pairs"] for key in keys)


def summarize_cell(records):
    """Report C minus B1 by pair, retaining nulls and excluding both calibration trials."""
    require(len(records) in (6, 10), "Expected two calibrations and two or four measured G3 pairs")
    start = records[0]["index"]
    local = []
    for i, row in enumerate(records):
        require(row["index"] == start + i, "Nonconsecutive G3 trial indices")
        require(
            all(row[k] == records[0][k] for k in ("cell", "suffix", "background")),
            "Trials from different G3 load points",
        )
        local.append(dict(row, index=i))

    paired = aggregate(local)
    measured = local[2:]
    summary = {
        field: dict(
            **paired["summary"][field],
            b1_median_ms=_arm_median(measured, "B1", field),
            c_median_ms=_arm_median(measured, "C", field),
        )
        for field in _SUMMARY
    }
    # Array position tracks the same measured pair across all four metrics, even for missing observations.
    pairs = paired["pairs"]
    return dict(
        pair_count=paired["pair_count"],
        summary=summary,
        pair_orders=[p["order"] for p in pairs],
        pair_deltas_ms={field: [p["delta_ms"][field] for p in pairs] for field in _PAIRED},
        by_order={
            order: {field: group["summary"][field]["median_ms"] for field in _PAIRED}
            for order, group in paired["by_order"].items()
        },
        peak_and_ttft_all_lower=_all_lower(summary, ("bg_append_max_gap_ms", "append_ttft_ms")),
        tpot_all_lower=_all_lower(summary, ("bg_tpot_mean_ms",)),
    )
