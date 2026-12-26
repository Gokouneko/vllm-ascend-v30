# SPDX-License-Identifier: Apache-2.0
"""Score the G5.31 cutoff on new requests without fitting another rule to this run."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import mean

import g513_verify
import g520_verify
import g521_verify
import g531_policy
import g531_verify
from g5_sweeps import CONFIRM_LENGTHS, CONFIRM_LOADS

CUTOFF = 3072
SEED_CELLS = len(CONFIRM_LENGTHS) * len(CONFIRM_LOADS)


def _quality(cases):
    # Count a case once even if the two comparisons reproduce the same difference.
    result = {}
    for turn in ("append", "reuse"):
        eligible = different = before_answer = visible = lost = 0
        for case in cases:
            keys = ("native1_vs_pcp1", "native2_vs_pcp2")
            pairs = [case["comparisons"][k] for k in keys]
            different += int(not all(p["same_inputs"][turn] for p in pairs))
            if not all(p["eligible"][turn] for p in pairs):
                continue
            eligible += 1
            differences = [
                change
                for k in keys
                for change in case["output_details"].get(k, {}).get("changes", [])
                if change["turn"] == turn and not change["visible_equal"]
            ]
            visible += int(bool(differences))
            before_answer += int(any(not change["answer_complete"] for change in differences))
            lost += int(
                any(
                    case["arms"][f"native{i}"]["correct"][turn] and not case["arms"][f"pcp{i}"]["correct"][turn]
                    for i in (1, 2)
                )
            )
        result[turn] = dict(
            eligible=eligible,
            different_inputs=different,
            excluded=len(cases) - eligible,
            visible_changes=visible,
            before_answer_complete=before_answer,
            lost=lost,
        )
    return result


def _score(rows, threshold):
    enabled = [threshold is not None and r["suffix"] >= threshold for r in rows]
    # A seed is reused at both loads and all four lengths. Count its direction
    # only once, and omit incomplete grids from this additional stability check.
    per_seed = []
    for seed in sorted({r["seed"] for r in rows}):
        group = [(r["delta"], on) for r, on in zip(rows, enabled) if r["seed"] == seed]
        if len(group) == SEED_CELLS:
            per_seed.append(dict(delta={k: mean(d[k] if on else 0 for d, on in group) for k in g531_policy.METRICS}))
    return dict(
        enabled=sum(enabled),
        timing=g531_policy._stats(rows, enabled),
        per_seed=g531_policy._stats(per_seed, [True] * len(per_seed)),
    )


def evaluate(cases):
    rows = []
    for case in cases:
        delta = {k: g513_verify._timing([case], k)["median_delta"] for k in g531_policy.METRICS}
        if None not in delta.values():
            rows.append(dict(seed=case["seed"], suffix=case["suffix"], delta=delta))
    scores = {"off": _score(rows, None)}
    scores.update({f"from_{n}": _score(rows, n) for n in CONFIRM_LENGTHS})
    return dict(
        offline_only=True,
        fixed_cutoff=CUTOFF,
        scored=len(rows),
        excluded=len(cases) - len(rows),
        scores=scores,
        paired_quality=_quality(cases),
        by_length={
            str(n): {k: g513_verify._timing([c for c in cases if c["suffix"] == n], k) for k in g531_policy.METRICS}
            for n in CONFIRM_LENGTHS
        },
    )


def _report(cases, label):
    return g531_verify._report(cases, label, lengths=CONFIRM_LENGTHS, loads=CONFIRM_LOADS, evaluate=evaluate)


def verify(root):
    return g513_verify.verify_repeats(
        root,
        "G532",
        g521_verify._observe,
        plan_flag="g532_confirm",
        summarize=_report,
        case_details=g520_verify._details,
        expected_cases=96,
        expected_groups=1,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    report = verify(parser.parse_args().root)
    print(json.dumps(report, separators=(",", ":"), allow_nan=False))
    raise SystemExit(0 if report["status"] == "G532_PASS" else 1)
