# SPDX-License-Identifier: Apache-2.0
"""Verify matched single-step PCP4 runs before comparing candidate activation policies."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import g513_verify
import g520_verify
import g521_verify
import g531_policy
from g1_verify import require
from g5_sweeps import LENGTHS, TRIGGER_LOADS


def _report(cases, label, *, lengths=LENGTHS, loads=TRIGGER_LOADS, evaluate=g531_policy.evaluate):
    keys = Counter((c["owner"], c["iteration"], c["seed"]) for c in cases)
    require(len(keys) == 12 and set(keys.values()) == {len(lengths) * len(loads)}, "Incomplete PCP4 input grid")
    require(len({seed for _, _, seed in keys}) == 12, "Repeated PCP4 seed across folds or owners")
    expected = Counter(keys.keys())
    owners = sorted({c["owner"] for c in cases})
    require(len(owners) == 2 and len({(owner, i) for owner, i, _ in keys}) == 12, "Expected two PCP4 owners per fold")
    by_background, reasons = {}, []
    for load in loads:
        selected = [c for c in cases if c["background"] == load]
        cells = {n: [c for c in selected if c["suffix"] == n] for n in lengths}
        for rows in cells.values():
            require(
                Counter((c["owner"], c["iteration"], c["seed"]) for c in rows) == expected,
                "Missing PCP4 owner or input at one length/load",
            )
            orders = Counter((c["owner"], c["order"]) for c in rows)
            require(len(orders) == 4 and set(orders.values()) == {3}, "Unbalanced PCP4 timing order")
            for turn in ("append", "reuse"):
                require({c["shards"][turn] for c in rows} == set(range(4)), "Incomplete PCP4 shard coverage")
        block = g513_verify._report(selected, label, lengths=lengths)
        block.pop("cases")
        block.pop("by_owner")
        for length, rows in cells.items():
            cell = block["by_length"][str(length)]
            cell["by_owner"] = {
                str(owner): g513_verify._block([c for c in rows if c["owner"] == owner]) for owner in owners
            }
        reasons.extend(f"bg{load}_{reason}" for reason in block["review_reasons"])
        by_background[str(load)] = block
    passed = all(b["status"] == f"{label}_PASS" for b in by_background.values())
    status = "REVIEW" if reasons else "PASS" if passed else "CANDIDATE"
    return dict(
        status=f"{label}_{status}",
        review_reasons=reasons,
        by_background=by_background,
        policy=evaluate(cases),
        cases=cases,
    )


def verify(root):
    return g513_verify.verify_repeats(
        root,
        "G531",
        g521_verify._observe,
        plan_flag="g531_trigger",
        summarize=_report,
        case_details=g520_verify._details,
        expected_cases=108,
        expected_groups=1,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    report = verify(parser.parse_args().root)
    print(json.dumps(report, separators=(",", ":"), allow_nan=False))
    raise SystemExit(0 if report["status"] == "G531_PASS" else 1)
