# SPDX-License-Identifier: Apache-2.0
"""Align output gaps to the sampled mixed-decode token from each worker trace."""

from __future__ import annotations

from collections import Counter
from math import isclose
from statistics import mean

from g1_verify import require
from g2_metrics import _stream
from g51_steps import candidates
from g516_window import WIDTH

CONTRIBUTIONS = ("mixed_share_ms", "next31_share_ms", "outside_share_ms")
METRICS = (
    "pre_send16_ms",
    "mixed_gap_ms",
    "next1_15_ms",
    "next16_31_ms",
    "mixed16_excess_ms",
    "mixed32_excess_ms",
    *CONTRIBUTIONS,
    "tpot_ms",
)


def _stream_metrics(gaps, send_index, anchor):
    """Index zero is the gap from output token zero to one, in milliseconds."""
    n = len(gaps)
    require(WIDTH <= send_index <= anchor and anchor + 32 <= n, "Incomplete G5.19 window")
    pre = mean(gaps[send_index - WIDTH : send_index])
    window = gaps[anchor : anchor + 32]
    mixed = window[0]
    outside = gaps[:anchor] + gaps[anchor + 32 :]
    result = dict(
        pre_send16_ms=pre,
        mixed_gap_ms=mixed,
        next1_15_ms=mean(window[1:16]),
        next16_31_ms=mean(window[16:]),
        mixed16_excess_ms=mean(window[:16]) - pre,
        mixed32_excess_ms=mean(window) - pre,
        mixed_share_ms=(mixed - pre) / n,
        next31_share_ms=(sum(window[1:]) - 31 * pre) / n,
        outside_share_ms=(sum(outside) - len(outside) * pre) / n,
        tpot_ms=mean(gaps),
    )
    require(
        isclose(pre + sum(result[k] for k in CONTRIBUTIONS), result["tpot_ms"], abs_tol=1e-9),
        "G5.19 gap contributions did not reconcile",
    )
    return result


def aligned(worker, turns, timing):
    """Use all streams or omit this trial. Never infer per-token times inside merged chunks."""
    append, streams = turns["append"], turns["bg"]
    send, first = append["send_ns"], append["first_ns"]
    require(streams and send < first, "Missing background streams or append interval")
    missing = Counter()
    rows, positions = [], []
    peaks = 0
    for i, row in enumerate(streams):
        info, intervals = _stream(row)
        if info["merged_chunks"]:
            missing["merged"] += 1
            continue
        options = {choice["position"] for choice in candidates(worker, turns, i)}
        if len(options) != 1:
            missing["ambiguous_position"] += 1
            continue
        # Output position p is zero-based. The preceding interval ends at token p.
        position = options.pop()
        anchor = position - 1
        j = next((k for k, (a, b) in enumerate(intervals) if a <= send < b), None)
        if j is None or j < WIDTH or anchor < j or anchor + 32 > len(intervals):
            missing["incomplete"] += 1
            continue
        gaps = [(b - a) / 1e6 for a, b in intervals]
        a, b = intervals[anchor]
        peak = max(y - x for x, y in intervals if x < first and y > send)
        peaks += int(a < first and b > send and b - a == peak)
        positions.append(position)
        rows.append(_stream_metrics(gaps, j, anchor))

    coverage = dict(streams=len(streams), aligned=len(rows), missing=dict(missing), peak_matches=peaks)
    if missing:
        return dict(timing=dict.fromkeys(METRICS), coverage=coverage)
    coverage.update(first_position=min(positions), last_position=max(positions))
    result = {k: mean(row[k] for row in rows) for k in METRICS}
    require(isclose(result["tpot_ms"], timing["bg_tpot_mean_ms"], abs_tol=1e-9), "G5.19 TPOT mismatch")
    if timing["bg_pre16_ms"] is not None:
        require(isclose(result["pre_send16_ms"], timing["bg_pre16_ms"], abs_tol=1e-9), "G5.19 baseline mismatch")
    return dict(timing=result, coverage=coverage)
