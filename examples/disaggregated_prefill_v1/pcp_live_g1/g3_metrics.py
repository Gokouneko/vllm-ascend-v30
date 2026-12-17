# SPDX-License-Identifier: Apache-2.0
"""Compact paired contrasts for a single G3 append length and background count."""

from __future__ import annotations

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
