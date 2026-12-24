# SPDX-License-Identifier: Apache-2.0
"""Compare two AllGather projection paths with each other and local decoding."""

from __future__ import annotations

import argparse
import json
from itertools import combinations
from pathlib import Path

import g516_verify
from g1_verify import require
from g2_verify import _read
from g5_plan import trial_dir
from g513_verify import verify_repeats
from g517_verify import summarize_three
from g518_plan import AUDITS, METHODS, ORDERS

PAIRS = (
    *((f"{m}1", f"{m}2") for m in METHODS),
    *((f"{a}{i}", f"{b}{i}") for a, b in combinations(METHODS, 2) for i in (1, 2)),
    *((f"audit_{m}", f"{m}{i}") for m in ("stock", "tuned") for i in (1, 2)),
)


def _observe(root, spec, pool, trial, residents, active, task):
    data, traces = g516_verify._observe(root, spec, pool, trial, residents, active, task)
    result, record, _ = data
    worker, _ = traces
    # g55_verify checks every rank's arm, operator mask, gate method, invocation counts
    # and physical height. Empty masks mean the default projections even with Triton installed.
    folder = trial_dir(root, trial)
    counts = {}
    for rank, device in enumerate(record["order"]):
        row = worker if rank == 0 else _read(folder / f"helper-{device}.json")
        receipt = row["g55"]
        counts[str(device)] = dict(rows=receipt["rows"], replacements=receipt["counts"])
    result["linear"] = dict(
        arm=worker["g59_arm"],
        operators=worker["g55"]["operators"],
        gate_impl=worker["g55"]["gate_impl"],
        by_device=counts,
    )
    if trial["mode"] == "C":
        require(
            result["hot_method"] == "gather" and result["gather_checked"] is trial["prefix_audit"],
            "Missing G5.18 AllGather evidence",
        )
    return data, traces


def _report(cases, label):
    return summarize_three(cases, label, METHODS, ORDERS, PAIRS, "operator_trajectory_changed")


def verify(root):
    return verify_repeats(root, "G518", _observe, orders=ORDERS, pairs=PAIRS, summarize=_report, audits=AUDITS)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    report = verify(parser.parse_args().root)
    print(json.dumps(report, separators=(",", ":"), allow_nan=False))
    raise SystemExit(0 if report["status"] == "G518_PASS" else 1)
