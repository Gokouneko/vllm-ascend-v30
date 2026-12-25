# SPDX-License-Identifier: Apache-2.0
"""Compare two fixed PCP widths and local execution on each matched input."""

from __future__ import annotations

import argparse
import json
from itertools import combinations
from pathlib import Path

import g520_verify
from g5_sweeps import phase_sweep
from g59_inputs import SHARD
from g513_verify import verify_repeats
from g517_verify import summarize_three
from g521_plan import AUDITS, METHODS, ORDERS


def comparison_pairs(methods):
    return (
        *((f"{m}1", f"{m}2") for m in methods),
        *((f"{a}{i}", f"{b}{i}") for a, b in combinations(methods, 2) for i in (1, 2)),
        *((f"audit_{m}", f"{m}{i}") for m in methods[1:] for i in (1, 2)),
    )


PAIRS = comparison_pairs(METHODS)


def _observe(root, spec, pool, trial, residents, active, task):
    data, traces = g520_verify._observe(root, spec, pool, trial, residents, active, task)
    result, record, _ = data
    result.update(width=record["width"], shard=record["shard"], shard_order=record["order"])
    timing = result["timing"]
    pre = timing["bg_pre16_ms"]
    # The send window is measurable even when the exact mixed output index is ambiguous.
    timing["full_adjusted_tpot_ms"] = timing["bg_tpot_mean_ms"] - pre if pre is not None else None
    if not phase_sweep(spec):
        timing["warm_plus_ttft_ms"] = timing["warm_ms"] + timing["append_ttft_ms"]
    return data, traces


def _details(spec, group, task, data, comparisons):
    extra = g520_verify._details(spec, group, task, data, comparisons)
    # The last prime token is position zero. G5.23 places one bucket per four-way shard.
    size = group[0]["suffix"] // 4 if spec.get("g523") or phase_sweep(spec) else SHARD
    offsets = {turn: bucket * size + size // 2 for turn, bucket in task["shards"].items()}
    extra.update(
        record_offsets=offsets,
        shard_order={slot: record["order"] for slot, (_, record, _) in data.items()},
        shards={
            slot: {turn: offset // record["shard"] for turn, offset in offsets.items()}
            for slot, (_, record, _) in data.items()
        },
    )
    return extra


def _report(cases, label, *, methods=METHODS, orders=ORDERS, change_reason="width_trajectory_changed", **options):
    report = summarize_three(cases, label, methods, orders, comparison_pairs(methods), change_reason, **options)
    for method in methods:
        coverage = [case["arms"][f"{method}{i}"]["coverage"] for case in cases for i in (1, 2)]
        report.setdefault("coverage", {})[method] = dict(
            timing_trials=len(coverage),
            aligned_trials=sum(not row["missing"] for row in coverage),
            streams=sum(row["streams"] for row in coverage),
            aligned_streams=sum(row["aligned"] for row in coverage),
            peak_matches=sum(row["peak_matches"] for row in coverage),
        )
    return report


def verify(root):
    return verify_repeats(
        root, "G521", _observe, orders=ORDERS, pairs=PAIRS, summarize=_report, audits=AUDITS, case_details=_details
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    report = verify(parser.parse_args().root)
    print(json.dumps(report, separators=(",", ":"), allow_nan=False))
    raise SystemExit(0 if report["status"] == "G521_PASS" else 1)
