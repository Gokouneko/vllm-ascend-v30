# SPDX-License-Identifier: Apache-2.0
"""Compare mirrored runs per input, without using the full diagnostic run in timing statistics."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import median

import g59_inputs
import g59_verify
import g512_verify
import review_g59
from g1_verify import require
from g2_verify import _read
from g5_plan import topology, trials
from g513_plan import ABBA, BAAB

MATCHED = (("native1", "pcp1"), ("native2", "pcp2"), ("native1", "native2"), ("pcp1", "pcp2"))
PAIRS = (*MATCHED, ("audit", "pcp1"), ("audit", "pcp2"))


def _case(root, spec, pool, group, residents, active, observe):
    first = group[0]
    task = g59_inputs.build(spec["model"], first["seed"], first["suffix"])
    data, traces, comparisons = {}, {}, {}
    for trial in group:
        key = trial["slot"]
        data[key], traces[key] = observe(root, spec, pool, trial, residents, active, task)
        data[key][0]["prefix_audit"] = trial["prefix_audit"]
    order = None
    if not first["warmup"] and first["variant"] != "drain":
        slots = tuple(data)
        require(slots in ((*ABBA, "audit"), (*BAAB, "audit")), "Incomplete repeated timing block")
        order = "ABBA" if slots[:-1] == ABBA else "BAAB"
        for left, right in PAIRS:
            pair = g59_verify._compare(data[left], data[right], match_tokens=True)
            pair["background_changes"] = [
                review_g59._change(traces[left], traces[right], diff)
                for diff in pair["first_changes"]
                if diff["turn"] == "bg"
            ]
            comparisons[f"{left}_vs_{right}"] = pair
    return dict(
        owner=first["owner"],
        suffix=first["suffix"],
        iteration=first["iteration"],
        seed=first["seed"],
        order=order,
        shard_order=list(pool.route(first["owner"], first["suffix"]).order),
        shards=task["shards"],
        arms={key: row for key, (row, _, _) in data.items()},
        comparisons=comparisons,
    )


def _timing(cases, metric):
    # Average the two runs of each arm BEFORE taking the per-input delta.
    # One ABBA/BAAB block is one observation. Never count repeated prompts as independent samples.
    turn = "reuse" if metric.startswith("reuse_") or metric in ("session_ms", "post_prime_ms") else "append"
    values, native_spread, pcp_spread, twice = [], [], [], 0
    for case in cases:
        pairs = case["comparisons"]
        if not all(pairs[f"{a}_vs_{b}"]["same_inputs"][turn] for a, b in MATCHED):
            continue
        n1, p1, p2, n2 = (case["arms"][key]["timing"][metric] for key in ABBA)
        if None in (n1, p1, p2, n2):
            continue
        values.append(((n1 + n2) / 2, (p1 + p2) / 2))
        twice += int(p1 < n1 and p2 < n2)
        native_spread.append(abs(n2 - n1))
        pcp_spread.append(abs(p2 - p1))
    result = g59_verify._timing(values)
    result.update(
        faster_twice=twice,
        native_repeat_abs_median=median(native_spread) if values else None,
        pcp_repeat_abs_median=median(pcp_spread) if values else None,
    )
    return result


def _block(cases):
    metrics = cases[0]["arms"]["native1"]["timing"]
    return dict(cases=len(cases), timing={key: _timing(cases, key) for key in metrics})


def _report(cases, label="G513"):
    by_length, review, compatible = {}, set(), True
    for suffix in (2048, 4096):
        rows = [case for case in cases if case["suffix"] == suffix]
        block = _block(rows)
        block["by_order"] = {order: _block([c for c in rows if c["order"] == order]) for order in ("ABBA", "BAAB")}
        block["pairs"] = {}
        for a, b in PAIRS:
            pair = g59_verify._paired(rows, a, b)
            # Audit trials include both checks. Only the four timed slots contribute to timing above.
            pair.pop("timing")
            key = f"{a}_vs_{b}"
            block["pairs"][key] = pair
            for turn, counts in pair["quality"].items():
                if counts["lost"]:
                    review.add(f"{key}_{turn}_lost")
                if not counts["both_correct"] + counts["lost"]:
                    review.add(f"{key}_{turn}_no_correct_reference")
        by_length[str(suffix)] = block
    for case in cases:
        for key, pair in case["comparisons"].items():
            if not all(pair["same_inputs"].values()):
                review.add("different_inputs")
            if not pair["same_outputs"]:
                compatible = False
                if key.startswith("audit_"):
                    review.add("audit_trajectory_changed")
                elif key in ("native1_vs_native2", "pcp1_vs_pcp2"):
                    review.add("repeat_trajectory_changed")
    status = f"{label}_REVIEW" if review else f"{label}_PASS" if compatible else f"{label}_CANDIDATE"
    return dict(
        status=status,
        review_reasons=sorted(review),
        by_length=by_length,
        by_owner={str(d): _block([c for c in cases if c["owner"] == d]) for d in sorted({c["owner"] for c in cases})},
        cases=cases,
    )


def verify(root):
    return verify_repeats(root, "G513", g512_verify._observe)


def verify_repeats(root, label, observe):
    spec = _read(root / "plan.json")
    require(spec.get(label.lower()) is True, f"Expected a {label} archive")
    sequence, pool = trials(spec), topology(spec)
    residents, active = {}, {}
    cases, warmup, drain = [], [], []
    start = 0
    while start < len(sequence):
        first = sequence[start]
        closing = first["variant"] == "drain"
        size = 1 if closing else 3 if first["warmup"] else 5
        case = _case(root, spec, pool, sequence[start : start + size], residents, active, observe)
        if closing:
            drain.append(case)
        elif first["warmup"]:
            warmup.append(case)
        else:
            cases.append(case)
        start += size
    require(not active and len(drain) == 3 and len(cases) == 24, f"Incomplete {label} run")
    require(len({pid for pid, _ in residents.values()}) == len(pool.devices), f"Missing or duplicate {label} process")
    return dict(
        devices=spec["devices"],
        trials=len(sequence),
        pcp_trials=sum(t["mode"] == "C" for t in sequence),
        warmup_trials=len(warmup) * 3,
        timing_trials=len(cases) * 4,
        audit_trials=len(cases),
        drain_trials=len(drain),
        groups_closed=len(drain),
        prefix_match_basis="tokens",
        warmup=warmup,
        drain=drain,
        **_report(cases, label),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    report = verify(parser.parse_args().root)
    print(json.dumps(report, indent=2, allow_nan=False))
    raise SystemExit(0 if report["status"] == "G513_PASS" else 1)
