# SPDX-License-Identifier: Apache-2.0
"""Pair fixed AllGather with local execution separately at each decode concurrency."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import g59_inputs
import g513_verify
import g518_verify
import g519_tokens
import g519_window
from g1_verify import require
from g520_plan import LOADS


def _observe(root, spec, pool, trial, residents, active, task):
    data, traces = g518_verify._observe(root, spec, pool, trial, residents, active, task)
    result, _, turns = data
    worker, _ = traces
    require(len(turns["bg"]) == trial["background"], "G5.20 decode load mismatch")
    if not trial["warmup"] and trial["slot"] not in ("audit", "drain"):
        timing = result["timing"]
        window = g519_window.aligned(worker, turns, timing)
        result["coverage"] = window["coverage"]
        # Preserve the full, unfiltered measurements even if the mixed position was ambiguous.
        timing.update(window["timing"])
        pre = window["timing"]["pre_send16_ms"]
        timing["adjusted_tpot_ms"] = timing["tpot_ms"] - pre if pre is not None else None
    return data, traces


def _details(spec, group, task, data, comparisons):
    background = group[0]["background"]
    require(all(t["background"] == background for t in group), "Mixed loads in one G5.20 block")
    changes = {}
    for key, pair in comparisons.items():
        a, b = key.split("_vs_")
        left, right = data[a][2], data[b][2]
        if left["prime"]["output_ids"] != right["prime"]["output_ids"]:
            # The original comparisons retain the prime change and flag invalid follow-up inputs.
            changes[key] = dict(prime_changed=True)
            continue
        if not pair["same_outputs"]:
            changes[key] = g519_tokens.compare(left, right, pair, g59_inputs._tokenizer(spec["model"]), task["answers"])
    return dict(background=background, output_details=changes)


def _report(cases, label):
    by_background, reasons = {}, []
    for count in LOADS:
        selected = [c for c in cases if c["background"] == count]
        require(len(selected) == 24, "Incomplete decode load")
        orders = Counter((c["owner"], c["order"]) for c in selected)
        require(len(orders) == 8 and set(orders.values()) == {3}, "Unbalanced owner orders")
        block = g513_verify._report(selected, label)
        block.pop("cases")
        for row in block["by_length"].values():
            require(row["cases"] == 12, "Incomplete G5.20 length")
        coverage = [arm["coverage"] for c in selected for slot, arm in c["arms"].items() if slot != "audit"]
        block.update(
            timing_trials=len(coverage),
            aligned_trials=sum(not x["missing"] for x in coverage),
            streams=sum(x["streams"] for x in coverage),
            aligned_streams=sum(x["aligned"] for x in coverage),
            peak_matches=sum(x["peak_matches"] for x in coverage),
        )
        reasons.extend(f"bg{count}_{reason}" for reason in block["review_reasons"])
        by_background[str(count)] = block
    keys = Counter((c["owner"], c["suffix"], c["iteration"], c["seed"]) for c in cases)
    require(len(keys) == 24 and set(keys.values()) == {2}, "G5.20 inputs not matched between loads")
    for i in range(0, len(cases), 2):
        a, b = cases[i : i + 2]
        require(
            a["background"] != b["background"]
            and a["order"] != b["order"]
            and all(a[k] == b[k] for k in ("owner", "suffix", "iteration", "seed", "shards")),
            "Expected adjacent G5.20 blocks for one input with reversed orders",
        )
    passed = all(b["status"] == f"{label}_PASS" for b in by_background.values())
    status = "REVIEW" if reasons else "PASS" if passed else "CANDIDATE"
    return dict(status=f"{label}_{status}", review_reasons=reasons, by_background=by_background, cases=cases)


def verify(root):
    return g513_verify.verify_repeats(
        root, "G520", _observe, summarize=_report, case_details=_details, expected_cases=48
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    report = verify(parser.parse_args().root)
    print(json.dumps(report, separators=(",", ":"), allow_nan=False))
    raise SystemExit(0 if report["status"] == "G520_PASS" else 1)
