# SPDX-License-Identifier: Apache-2.0
"""Audit fixed group lifetime on all ranks and compare identical operators with different link lifetimes."""

from __future__ import annotations

import argparse
import json
import math
from itertools import combinations
from pathlib import Path

import g59_inputs
import g59_verify
import review_g59
from g1_verify import require
from g2_verify import _read
from g5_plan import resolve, topology, trial_dir, trials
from g510_plan import VARIANTS

PAIRS = (("native", "inline"), ("native", "resident"), ("inline", "resident"))


def _links(folder, trial, route, worker, active):
    """Reconstruct one physical pool across owner changes, independently of the worker's cache."""
    variant, index = trial["variant"], trial["index"]
    if variant == "native":
        require(route.width == 1 and "g510" not in worker, "Unexpected communicator on native path")
        return []
    group = route.members
    if variant == "resident" and group not in active:
        require(trial["warmup"], "Communicator first opened during measurement")
        active[group] = index
    created = index if variant == "inline" else active.get(group)
    require(created is not None and route.width > 1, "G5.10 group was not opened")
    receipts = []
    for rank, device in enumerate(route.order):
        row = worker if rank == 0 else _read(folder / f"helper-{device}.json")
        link = row.get("g510")
        require(
            isinstance(link, dict)
            and link.get("variant") == variant
            and type(link.get("created_trial")) is int
            and link["created_trial"] == created
            and link.get("closed") is (variant in ("inline", "drain"))
            and link.get("reused") is (created != index)
            and all(
                type(link.get(key)) in (int, float) and math.isfinite(link[key]) and link[key] >= 0
                for key in ("setup_ms", "release_ms")
            ),
            f"Wrong G5.10 link lifetime for D{device} in trial {index}",
        )
        receipts.append(
            dict(device=device, **{k: link[k] for k in ("created_trial", "reused", "closed", "setup_ms", "release_ms")})
        )
    if variant == "drain":
        del active[group]
    return receipts


def _observe(root, spec, pool, trial, residents, active, task):
    result, record, turns = g59_verify._observe(root, spec, pool, trial, residents, task)
    folder = trial_dir(root, trial)
    worker = _read(folder / "worker.json")
    route = resolve(pool, trial, trial["suffix"])
    links = _links(folder, trial, route, worker, active)
    result["links"] = links
    timing = review_g59._timing(result, worker, turns)
    timing.update(
        setup_ms=links[0]["setup_ms"] if links else 0,
        release_ms=links[0]["release_ms"] if links else 0,
        prime_to_last_ms=(turns["prime"]["last_ns"] - turns["prime"]["send_ns"]) / 1e6,
        session_ms=(turns["reuse"]["done_ns"] - turns["prime"]["send_ns"]) / 1e6,
    )
    result["timing"] = timing
    return (result, record, turns), (worker, turns)


def _case(root, spec, pool, group, residents, active, variants, observe, *, match_tokens=False):
    trial = group[0]
    task = g59_inputs.build(spec["model"], trial["seed"], trial["suffix"])
    data, traces, comparisons = {}, {}, {}
    for t in group:
        key = t["slot"] if match_tokens else t.get("check", t["variant"])
        data[key], traces[key] = observe(root, spec, pool, t, residents, active, task)
    if trial["variant"] != "drain":
        require(set(data) == set(variants), "Missing fixed-group comparison arm")
        for a, b in combinations(variants, 2):
            pair = g59_verify._compare(data[a], data[b], match_tokens=match_tokens)
            pair["background_changes"] = [
                review_g59._change(traces[a], traces[b], diff) for diff in pair["first_changes"] if diff["turn"] == "bg"
            ]
            comparisons[f"{a}_vs_{b}"] = pair
    return dict(
        owner=trial["owner"],
        suffix=trial["suffix"],
        seed=trial["seed"],
        iteration=trial["iteration"],
        shard_order=list(pool.route(trial["owner"], trial["suffix"]).order),
        shards=task["shards"],
        arms={variant: row for variant, (row, _, _) in data.items()},
        comparisons=comparisons,
    )


def _report(cases, *, label="G510", variants=VARIANTS):
    by_length, review = {}, set()
    compatible = True
    for suffix in (2048, 4096):
        block = [case for case in cases if case["suffix"] == suffix]
        pairs = {f"{a}_vs_{b}": g59_verify._paired(block, a, b) for a, b in combinations(variants, 2)}
        for key, pair in pairs.items():
            for turn, counts in pair["quality"].items():
                if counts["lost"]:
                    review.add(f"{key}_{turn}_lost")
                if not counts["both_correct"] + counts["lost"]:
                    review.add(f"{key}_{turn}_no_correct_reference")
        by_length[str(suffix)] = dict(cases=len(block), pairs=pairs)
    for case in cases:
        for key, pair in case["comparisons"].items():
            if not pair["same_prefix"] or not all(pair["same_inputs"].values()):
                review.add("different_inputs")
            if not pair["same_outputs"]:
                compatible = False
                if key == f"{variants[1]}_vs_{variants[2]}":
                    review.add("link_variant_trajectory_changed" if label == "G510" else "readback_trajectory_changed")
    status = f"{label}_REVIEW" if review else f"{label}_PASS" if compatible else f"{label}_CANDIDATE"
    return dict(status=status, review_reasons=sorted(review), by_length=by_length, cases=cases)


def verify(root):
    return verify_groups(root, "G510", VARIANTS, _observe)


def verify_groups(root, label, variants, observe, *, match_tokens=False, summarize=_report):
    spec = _read(root / "plan.json")
    require(spec.get(label.lower()) is True, f"Expected a {label} archive")
    sequence, pool = trials(spec), topology(spec)
    residents, active = {}, {}
    cases, warmup, drain = [], [], []
    start = 0
    while start < len(sequence):
        first = sequence[start]
        closing = first["variant"] == "drain"
        end = start + (1 if closing else len(variants))
        case = _case(
            root, spec, pool, sequence[start:end], residents, active, variants, observe, match_tokens=match_tokens
        )
        if closing:
            drain.append(case)
        elif first["warmup"]:
            warmup.append(case)
        else:
            cases.append(case)
        start = end
    require(not active and len(drain) == 3, "Incomplete G5.10 group cleanup")
    require(len({pid for pid, _ in residents.values()}) == len(pool.devices), "Missing or duplicate G5.10 process")
    return dict(
        devices=spec["devices"],
        trials=len(sequence),
        pcp_trials=sum(t["mode"] == "C" for t in sequence),
        warmup_trials=len(warmup) * len(variants),
        measured_trials=len(cases) * len(variants),
        drain_trials=len(drain),
        groups_closed=len(drain),
        warmup=warmup,
        drain=drain,
        **summarize(cases, label=label, variants=variants),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    report = verify(parser.parse_args().root)
    print(json.dumps(report, indent=2, allow_nan=False))
    raise SystemExit(0 if report["status"] == "G510_PASS" else 1)
