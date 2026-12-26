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


def _case(root, spec, pool, group, residents, active, observe, orders, pairs, audits, case_details=None):
    first = group[0]
    task = g59_inputs.for_run(spec, first["seed"], first["suffix"])
    data, traces, comparisons = {}, {}, {}
    for trial in group:
        key = trial["slot"]
        data[key], traces[key] = observe(root, spec, pool, trial, residents, active, task)
        data[key][0]["prefix_audit"] = trial["prefix_audit"]
    order = None
    if not first["warmup"] and first["variant"] != "drain":
        slots = tuple(data)
        order = orders.get(slots[: -len(audits)])
        require(order is not None and slots[-len(audits) :] == audits, "Incomplete repeated timing block")
        for left, right in pairs:
            pair = g59_verify._compare(data[left], data[right], match_tokens=True)
            pair["background_changes"] = [
                review_g59._change(traces[left], traces[right], diff)
                for diff in pair["first_changes"]
                if diff["turn"] == "bg"
            ]
            comparisons[f"{left}_vs_{right}"] = pair
    extra = case_details(spec, group, task, data, comparisons) if case_details else {}
    if "shard_order" not in extra:
        extra.update(shard_order=list(pool.route(first["owner"], first["suffix"]).order), shards=task["shards"])
    return dict(
        **extra,
        owner=first["owner"],
        suffix=first["suffix"],
        iteration=first["iteration"],
        seed=first["seed"],
        order=order,
        arms={key: row for key, (row, _, _) in data.items()},
        comparisons=comparisons,
    )


def _timing(cases, metric, left="native", right="pcp"):
    # Average the two runs of each arm BEFORE taking the per-input delta.
    # Each block is one observation. Never count repeated prompts as independent samples.
    a1, a2, b1, b2 = f"{left}1", f"{left}2", f"{right}1", f"{right}2"
    matched = ((a1, b1), (a2, b2), (a1, a2), (b1, b2))
    turn = "reuse" if metric.startswith("reuse_") or metric in ("session_ms", "post_prime_ms") else "append"
    values, left_spread, right_spread, twice = [], [], [], 0
    for case in cases:
        pairs = case["comparisons"]
        if not all(pairs[f"{a}_vs_{b}"]["same_inputs"][turn] for a, b in matched):
            continue
        x1, y1, y2, x2 = (case["arms"][key]["timing"][metric] for key in (a1, b1, b2, a2))
        if None in (x1, y1, y2, x2):
            continue
        values.append(((x1 + x2) / 2, (y1 + y2) / 2))
        twice += int(y1 < x1 and y2 < x2)
        left_spread.append(abs(x2 - x1))
        right_spread.append(abs(y2 - y1))
    result = g59_verify._timing(values)
    result["faster_twice"] = twice
    result[f"{left}_repeat_abs_median"] = median(left_spread) if values else None
    result[f"{right}_repeat_abs_median"] = median(right_spread) if values else None
    return result


def _block(cases):
    metrics = cases[0]["arms"]["native1"]["timing"]
    return dict(cases=len(cases), timing={key: _timing(cases, key) for key in metrics})


def _report(cases, label="G513", *, lengths=(2048, 4096)):
    by_length, review, compatible = {}, set(), True
    for suffix in lengths:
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


def verify_repeats(
    root,
    label,
    observe,
    *,
    orders=None,
    pairs=PAIRS,
    summarize=_report,
    audits=("audit",),
    case_details=None,
    expected_cases=24,
    expected_groups=3,
    plan_flag=None,
):
    if orders is None:
        orders = {ABBA: "ABBA", BAAB: "BAAB"}
    timed_slots = len(next(iter(orders)))
    warmup_slots = timed_slots // 2 + len(audits)
    spec = _read(root / "plan.json")
    require(spec.get(plan_flag or label.lower()) is True, f"Expected a {label} archive")
    sequence, pool = trials(spec), topology(spec)
    residents, active = {}, {}
    cases, warmup, drain = [], [], []
    start = 0
    while start < len(sequence):
        first = sequence[start]
        closing = first["variant"] == "drain"
        size = 1 if closing else warmup_slots if first["warmup"] else timed_slots + len(audits)
        case = _case(
            root,
            spec,
            pool,
            sequence[start : start + size],
            residents,
            active,
            observe,
            orders,
            pairs,
            audits,
            case_details,
        )
        if closing:
            drain.append(case)
        elif first["warmup"]:
            warmup.append(case)
        else:
            cases.append(case)
        start += size
    require(not active and len(drain) == expected_groups and len(cases) == expected_cases, f"Incomplete {label} run")
    require(len({pid for pid, _ in residents.values()}) == len(pool.devices), f"Missing or duplicate {label} process")
    return dict(
        devices=spec["devices"],
        trials=len(sequence),
        pcp_trials=sum(t["mode"] == "C" for t in sequence),
        warmup_trials=len(warmup) * warmup_slots,
        timing_trials=len(cases) * timed_slots,
        audit_trials=len(cases) * len(audits),
        drain_trials=len(drain),
        groups_closed=len(drain),
        prefix_match_basis="tokens",
        warmup=warmup,
        drain=drain,
        **summarize(cases, label),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    report = verify(parser.parse_args().root)
    print(json.dumps(report, indent=2, allow_nan=False))
    raise SystemExit(0 if report["status"] == "G513_PASS" else 1)
