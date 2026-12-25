# SPDX-License-Identifier: Apache-2.0
"""Audit a fixed-owner Qwen3 length sweep and separate TTFT from prefix cost sensitivity."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import g521_verify
from g1_verify import require
from g513_verify import verify_repeats
from g517_verify import KEY_METRICS
from g521_plan import AUDITS, ORDERS
from g523_plan import LENGTH_ORDERS, LENGTHS

OWNER_METRICS = (*KEY_METRICS, "full_adjusted_tpot_ms", "half_warm_plus_ttft_ms", "warm_plus_ttft_ms")


def _observe(root, spec, pool, trial, residents, active, task):
    data, traces = g521_verify._observe(root, spec, pool, trial, residents, active, task)
    timing = data[0]["timing"]
    # Sensitivity only. The actual warm transfer happened during prime.
    timing["half_warm_plus_ttft_ms"] = timing["append_ttft_ms"] + 0.5 * timing["warm_ms"]
    return data, traces


def check_sweep(cases, *slots, length_orders=LENGTH_ORDERS):
    owners = {case["owner"] for case in cases}
    require(len(owners) == 2, "Expected two initiating devices")
    for owner in owners:
        rows = [r for r in cases if r["owner"] == owner]
        orders = []
        for iteration in range(1, 7):
            block = [r for r in rows if r["iteration"] == iteration]
            require(len({(r["seed"], r["order"]) for r in block}) == 1, "Unmatched length sweep")
            orders.append(tuple(r["suffix"] for r in block))
        require(Counter(orders) == Counter(length_orders), "Uneven length order")
        for length in length_orders[0]:
            selected = [r for r in rows if r["suffix"] == length]
            for turn in ("append", "reuse"):
                for slot in slots:
                    ranks = {r["shards"][slot][turn] for r in selected}
                    require(ranks == set(range(4)), "Missing four-way retrieval coverage")


def _report(cases, label):
    check_sweep(cases, "four1")
    report = g521_verify._report(cases, label, lengths=LENGTHS, owner_metrics=OWNER_METRICS)
    report["prefix_timing"] = "prepared_during_prime"
    return report


def verify(root):
    return verify_repeats(
        root,
        "G523",
        _observe,
        orders=ORDERS,
        pairs=g521_verify.PAIRS,
        summarize=_report,
        audits=AUDITS,
        case_details=g521_verify._details,
        expected_cases=36,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    report = verify(parser.parse_args().root)
    print(json.dumps(report, separators=(",", ":"), allow_nan=False))
    raise SystemExit(0 if report["status"] == "G523_PASS" else 1)
