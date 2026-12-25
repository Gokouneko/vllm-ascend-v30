# SPDX-License-Identifier: Apache-2.0
"""Compare the change in PCP benefit between matched 4096 and 8192 appends."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import median

import g524_verify
from g1_verify import require
from g5_sweeps import LONG_LENGTHS
from g513_verify import _timing
from g523_plan import LONG_ORDERS

METRICS = (
    "bg_append_max_gap_ms",
    "bg_tpot_mean_ms",
    "full_adjusted_tpot_ms",
    "bg_peak_contribution_ms",
    "bg_other_contribution_ms",
    "bg_pre16_ms",
    "append_ttft_ms",
    "prefix_budget_ms",
)


def length_effect(cases, method, metric):
    # Pair the within-length deltas by owner and seed. Do not subtract two population medians.
    pairs = {}
    for row in cases:
        key = (row["owner"], row["seed"])
        arm = pairs.setdefault(key, {})
        require(row["suffix"] not in arm, "Repeated G5.25 length for the same owner and seed")
        arm[row["suffix"]] = _timing([row], metric, "native", method)["median_delta"]
    changes = []
    for pair in pairs.values():
        require(set(pair) == set(LONG_LENGTHS), "Missing matched G5.25 length")
        short, long = (pair[n] for n in LONG_LENGTHS)
        if short is not None and long is not None:
            changes.append(long - short)
    return dict(
        n=len(changes),
        median_delta=median(changes) if changes else None,
        more_favorable_at_8192=sum(value < 0 for value in changes),
    )


def _report(cases, label):
    report = g524_verify._report(cases, label, length_orders=LONG_ORDERS)
    report["length_effect"] = {
        method: {metric: length_effect(cases, method, metric) for metric in METRICS} for method in ("early", "late")
    }
    return report


def verify(root):
    return g524_verify.verify_sweep(root, "G525", _report, expected_cases=24)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    report = verify(parser.parse_args().root)
    print(json.dumps(report, separators=(",", ":"), allow_nan=False))
    raise SystemExit(0 if report["status"] == "G525_PASS" else 1)
