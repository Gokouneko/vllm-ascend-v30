# SPDX-License-Identifier: Apache-2.0
"""Audit real append-time prefix transfers without charging the same interval twice."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import g521_verify
from g513_verify import verify_repeats
from g517_verify import KEY_METRICS
from g523_plan import LENGTH_ORDERS
from g523_verify import check_sweep
from g524_plan import AUDITS, METHODS, ORDERS

PAIRS = g521_verify.comparison_pairs(METHODS)
OWNER_METRICS = (
    *KEY_METRICS,
    "full_adjusted_tpot_ms",
    "prefix_gather_ms",
    "prefix_collective_ms",
    "prefix_budget_ms",
    "deferred_prefix_ms",
    "worker_before_mixed_excluding_prefix_ms",
)


def _observe(root, spec, pool, trial, residents, active, task):
    data, traces = g521_verify._observe(root, spec, pool, trial, residents, active, task)
    arm = data[0]
    arm["prefix_phase"] = trial["prefix_phase"]
    timing = arm["timing"]
    # The client already times the late transfer inside append TTFT.
    late = trial["prefix_phase"] == "append"
    deferred = timing["warm_ms"] if late else 0.0
    timing.update(
        deferred_prefix_ms=deferred,
        worker_before_mixed_excluding_prefix_ms=timing["worker_to_mixed_ms"] - deferred,
        prefix_budget_ms=timing["append_ttft_ms"] + (0.0 if late else timing["warm_ms"]),
    )
    return data, traces


def _report(cases, label, *, length_orders=LENGTH_ORDERS):
    check_sweep(cases, "early1", "late1", length_orders=length_orders)
    report = g521_verify._report(
        cases,
        label,
        methods=METHODS,
        orders=ORDERS,
        change_reason="prefix_trajectory_changed",
        lengths=length_orders[0],
        owner_metrics=OWNER_METRICS,
    )
    report["prefix_timing"] = "prime_vs_append_with_prejoined_helpers"
    return report


def verify(root):
    return verify_sweep(root, "G524", _report, expected_cases=36)


def verify_sweep(root, label, summarize, *, expected_cases):
    return verify_repeats(
        root,
        label,
        _observe,
        orders=ORDERS,
        pairs=PAIRS,
        summarize=summarize,
        audits=AUDITS,
        case_details=g521_verify._details,
        expected_cases=expected_cases,
        expected_groups=1,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    report = verify(parser.parse_args().root)
    print(json.dumps(report, separators=(",", ":"), allow_nan=False))
    raise SystemExit(0 if report["status"] == "G524_PASS" else 1)
