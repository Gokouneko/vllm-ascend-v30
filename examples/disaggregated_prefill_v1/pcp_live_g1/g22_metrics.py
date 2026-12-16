# SPDX-License-Identifier: Apache-2.0
"""Within-stream reference gaps and order-balanced C minus B1 contrasts for G2.2."""

from __future__ import annotations

from bisect import bisect_right
from math import isfinite
from statistics import mean, median

import g2_metrics
import g21_metrics
from g1_verify import require
from g22_plan import trials

_WINDOW = 32
_FIELDS = (
    "bg_tpot_mean_ms",
    "bg_append_max_gap_ms",
    "append_ttft_ms",
    "d_mixed_ms",
    "d_exchange_ms",
    "bg_peak_excess_ms",
    "bg_tpot_without_peak_ms",
    "bg_pre_send_gap_ms",
    "bg_post_append_gap_ms",
    "bg_peak_minus_pre_ms",
    "bg_first32_gap_ms",
    "bg_first32_minus_pre_ms",
    "bg_tpot_minus_pre_ms",
)


def _difference(value, reference):
    if value is None or reference is None:
        return None
    delta = value - reference
    require(isfinite(delta), "Nonfinite G2.2 timing difference")
    return delta


def summarize(rows):
    """Add equally weighted means. Each background stream supplies its own pre-send reference."""
    summary = g21_metrics.summarize(rows)
    append, indexed = g2_metrics._index(rows)
    bg = summary["background"]
    for item in bg:
        window = None
        if not item["merged_chunks"]:
            # The gap spanning injection counts in full, even if the end arrives after append TTFT.
            times = [t for t, _ in indexed[item["index"]]["chunks"]]
            start = bisect_right(times, append["send_ns"]) - 1
            if start >= 0 and start + _WINDOW < len(times):
                window = (times[start + _WINDOW] - times[start]) / _WINDOW / 1e6
        pre = item["pre_send_gap_ms"]
        item.update(
            first32_gap_ms=window,
            first32_minus_pre_ms=_difference(window, pre),
            peak_minus_pre_ms=_difference(item["append_max_gap_ms"], pre),
            tpot_minus_pre_ms=_difference(item["tpot_ms"], pre),
        )
    for field in ("first32_gap_ms", "first32_minus_pre_ms", "peak_minus_pre_ms", "tpot_minus_pre_ms"):
        values = [item[field] for item in bg]
        summary[f"bg_{field}"] = mean(values) if None not in values else None
    return summary


def _summary(pairs):
    """Retain coverage for every metric. A missing pair suppresses its group statistics."""
    result = {}
    for key in _FIELDS:
        values = [pair["delta_ms"][key] for pair in pairs]
        valid = len(values) - values.count(None)
        complete = valid == len(values)
        result[key] = dict(
            valid_pairs=valid,
            median_ms=median(values) if complete else None,
            min_ms=min(values) if complete else None,
            max_ms=max(values) if complete else None,
            c_wins=sum(v < 0 for v in values) if complete else None,
        )
    return result


def aggregate(trial_summaries):
    """Summarize verified matched trials. One observation per pair, excluding the two calibration runs."""
    expected = trials((len(trial_summaries) - 2) // 2)
    require(len(expected) == len(trial_summaries), "Incomplete G2.2 pair")
    for trial, spec in zip(trial_summaries, expected):
        require(all(trial.get(k) == v for k, v in spec.items()), "Incorrect G2.2 trial order")

    pairs = []
    for first, second in zip(trial_summaries[2::2], trial_summaries[3::2]):
        b, c = (first, second) if first["mode"] == "B1" else (second, first)
        delta = {key: _difference(c["metrics"][key], b["metrics"][key]) for key in _FIELDS}
        pairs.append(dict(pair=first["pair"], order=f"{first['mode']}_{second['mode']}", delta_ms=delta))

    by_order = {}
    for order in ("B1_C", "C_B1"):
        group = [p for p in pairs if p["order"] == order]
        by_order[order] = dict(pair_count=len(group), summary=_summary(group))
    return dict(pair_count=len(pairs), pairs=pairs, summary=_summary(pairs), by_order=by_order)
