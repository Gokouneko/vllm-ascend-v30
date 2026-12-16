# SPDX-License-Identifier: Apache-2.0
"""Separate the append-window peak from the rest of each G2.1 background stream."""

from __future__ import annotations

from statistics import mean

import g2_metrics
from g1_verify import require


def _gap_stats(row, info, append):
    """Use the same full interval as G2, even when the largest gap straddles a TTFT boundary."""
    peak = info["append_max_gap_ms"]
    count = row["n_tokens"] - 1
    rest = None
    if peak is not None and count > 1:
        # Subtract exactly one peak, including in the case of a tie. Retain all other gaps.
        rest = ((row["last_ns"] - row["first_ns"]) / 1e6 - peak) / (count - 1)
    stats = dict(
        tpot_without_peak_ms=rest,
        peak_share_ms=peak / count if peak is not None else None,
        peak_excess_ms=info["tpot_ms"] - rest if rest is not None else None,
    )

    # Whole intervals only. Never trim a crossing gap or invent per-token times inside a chunk.
    times = [t for t, _ in row["chunks"]]
    intervals = list(zip(times, times[1:])) if not info["merged_chunks"] else []
    for name, start, end in (
        ("pre_send", row["first_ns"], append["send_ns"]),
        ("append_decode", append["first_ns"], append["done_ns"]),
        ("post_append", append["done_ns"], row["last_ns"]),
    ):
        gaps = [b - a for a, b in intervals if start <= a and b <= end]
        stats[f"{name}_gap_count"] = len(gaps)
        stats[f"{name}_gap_ms"] = mean(gaps) / 1e6 if gaps else None
    return stats


def summarize(rows):
    """Extend G2 timings with equally weighted per-stream means for the same background cohort."""
    summary = g2_metrics.summarize(rows)
    append, indexed = g2_metrics._index(rows)
    for turn in ("prime", "reuse"):
        matches = [r for r in rows if r["turn"] == turn]
        require(len(matches) == 1, f"Expected one {turn} stream")
        row = matches[0]
        info, _ = g2_metrics._stream(row)
        if turn == "prime":
            summary["prime_to_last_ms"] = (row["last_ns"] - row["send_ns"]) / 1e6
        else:
            summary["reuse_ttft_ms"] = info["ttft_ms"]

    bg = summary["background"]
    for item in bg:
        item.update(_gap_stats(indexed[item["index"]], item, append))

    for key in (
        "tpot_without_peak_ms",
        "peak_share_ms",
        "peak_excess_ms",
        "pre_send_gap_ms",
        "append_decode_gap_ms",
        "post_append_gap_ms",
    ):
        values = [r[key] for r in bg]
        # Do not silently drop short or partially observable streams from a window.
        summary[f"bg_{key}"] = mean(values) if None not in values else None
    return summary


def compare_metrics(left_summary, right_summary):
    """Return right minus left for matched experiments after the caller validates both arms."""
    return {
        key: right_summary[key] - value if value is not None and right_summary.get(key) is not None else None
        for key, value in left_summary.items()
        if key.endswith("_ms")
    }
