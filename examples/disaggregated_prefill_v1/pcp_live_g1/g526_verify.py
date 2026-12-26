# SPDX-License-Identifier: Apache-2.0
"""Verify G5.26 or G5.27 on both deployments and pair the same owner's identical inputs."""

from __future__ import annotations

import argparse
import json
from itertools import groupby
from pathlib import Path

import g59_inputs
import g59_verify
import g526_metrics
from g1_verify import require
from g2_verify import _read
from g5_plan import trials
from g5_sweeps import chunk_stage
from g513_verify import _timing
from g517_verify import summarize_three
from g523_verify import check_sweep
from g524_plan import AUDITS, METHODS, ORDERS, WARMUP
from g524_verify import PAIRS
from g526_evidence import inspect_trial
from g526_plan import SUFFIX, deployments, threshold

PRIMARY = (
    "bg_append_max_gap_ms",
    "bg_tpot_mean_ms",
    "full_adjusted_tpot_ms",
    "mixed_gap_excess_ms",
    "mixed_tpot_excess_ms",
    "append_ttft_ms",
    "prefix_budget_ms",
    "mixed_ms",
    "exchange_ms",
    "warm_ms",
)


def _plans(root):
    specs = {name: _read(root / name / "plan.json") for name in ("single", "chunked")}
    schedules = deployments(specs["single"])
    jobs, commands = {}, {}
    for name, chunks in schedules.items():
        folder = root / name
        spec = specs[name]
        require(
            deployments(spec) == schedules and spec["chunks"] == chunks and not (folder / "failure.json").exists(),
            f"Invalid {name} deployment or mismatched experiments",
        )
        jobs[name] = trials(spec)
        commands[name] = _read(folder / "commands.json")
        option = "--long-prefill-token-threshold"
        require(option not in commands[name]["prefiller"][0], "Step limit must be decoder-only")
        for device in spec["devices"]:
            cmd, visible, _ = commands[name][f"d{device}"]
            require(
                visible == device
                and "--enable-chunked-prefill" in cmd
                and cmd[cmd.index("--max-num-batched-tokens") + 1] == "8320"
                and cmd[cmd.index("--worker-cls") + 1] == "g5_worker.G5Worker"
                and "--no-async-scheduling" in cmd,
                "Incorrect decoder settings",
            )
            require(cmd.count(option) == int(chunks > 1), "Wrong decoder chunk option")
            if chunks > 1:
                i = cmd.index(option)
                require(cmd[i + 1] == str(threshold(chunks)), "Unexpected decoder step limit")
                del cmd[i : i + 2]
    require(
        specs["single"]["deployment_order"] == specs["chunked"]["deployment_order"]
        and sorted(specs["single"]["deployment_order"]) == sorted(schedules)
        and commands["single"] == commands["chunked"]
        and all(specs["single"][k] == specs["chunked"][k] for k in ("model", "devices", "seed", "p_device"))
        and [dict(t, chunks=schedules["chunked"]) for t in jobs["single"]] == jobs["chunked"],
        "Mismatched decoder services or plans",
    )
    return specs, jobs


def _case(trial, arms, model, task):
    order = ORDERS.get(tuple(arms)[: -len(AUDITS)])
    require(order and tuple(arms)[-len(AUDITS) :] == AUDITS, "Incomplete mirrored block")
    # Record the actual location of each question's answer, including its step.
    size = SUFFIX // trial["chunks"]
    offsets = {turn: b * 2048 + 1024 for turn, b in task["shards"].items()}
    return dict(
        owner=trial["owner"],
        seed=trial["seed"],
        iteration=trial["iteration"],
        suffix=SUFFIX,
        order=order,
        arms={k: v[0] for k, v in arms.items()},
        comparisons={f"{a}_vs_{b}": g526_metrics.compare(arms[a], arms[b], model, task) for a, b in PAIRS},
        record_offsets=offsets,
        record_steps={turn: pos // size for turn, pos in offsets.items()},
        shards={
            slot: {turn: pos % size // arm[0]["steps"][0]["shard"] for turn, pos in offsets.items()}
            for slot, arm in arms.items()
        },
    )


def _cross(method, blocks, model, task):
    arms, comparisons = {}, {}
    for name, (case, data) in blocks.items():
        for i in (1, 2):
            arms[f"{name}{i}"] = data[f"{method}{i}"][0]
        comparisons[f"{name}1_vs_{name}2"] = case["comparisons"][f"{method}1_vs_{method}2"]
    for i in (1, 2):
        comparisons[f"single{i}_vs_chunked{i}"] = g526_metrics.compare(
            blocks["single"][1][f"{method}{i}"], blocks["chunked"][1][f"{method}{i}"], model, task
        )
    return dict(arms=arms, comparisons=comparisons, owner=blocks["single"][0]["owner"])


def _deployment(jobs, cases, label="G526"):
    block = summarize_three(
        cases,
        label,
        METHODS,
        ORDERS,
        PAIRS,
        "prefix_trajectory_changed",
        lengths=(SUFFIX,),
        owner_metrics=PRIMARY,
    )
    details = block.pop("by_length")[str(SUFFIX)]
    details.pop("cases")
    block.update(
        **details,
        trials=len(jobs),
        pcp_trials=sum(t["mode"] == "C" for t in jobs),
        warmup_trials=sum(t["warmup"] for t in jobs),
        timing_trials=len(cases) * 6,
        audit_trials=len(cases) * 2,
        drain_trials=1,
    )
    return block


def _stats(rows, metrics):
    return {key: _timing(rows, key, "single", "chunked") for key in metrics}


def verify(root):
    specs, jobs = _plans(root)
    label = chunk_stage(specs["single"]).upper()
    residents, active = ({name: {} for name in specs} for _ in range(2))
    cases = {name: [] for name in specs}
    cross = {method: [] for method in METHODS}
    paired = []
    model = specs["single"]["model"]
    # Consume both deployments block-by-block. Only the current prompts and token streams stay in memory.
    for _, items in groupby(jobs["single"], key=lambda t: (t["iteration"], t["owner"])):
        group = list(items)
        first = group[0]
        task = g59_inputs.for_run(specs["single"], first["seed"], SUFFIX)
        timed = not first["warmup"] and first["variant"] != "drain"
        blocks = {}
        for name in specs:
            data = {}
            for item in group:
                t = jobs[name][item["index"]]
                record, turns, evidence = inspect_trial(root / name, specs[name], t, residents[name], active[name])
                arm = g526_metrics.measure(specs[name], t, record, turns, evidence, task)
                data[t["slot"]] = (arm, record, turns, evidence["starts"])
            if timed:
                case = _case(jobs[name][first["index"]], data, model, task)
                cases[name].append(case)
                blocks[name] = (case, data)
            else:
                require(tuple(data) == (WARMUP if first["warmup"] else ("drain",)), "Incomplete controls")
        if timed:
            row = dict(owner=first["owner"], seed=first["seed"], comparisons={})
            for method in METHODS:
                pair = _cross(method, blocks, model, task)
                cross[method].append(pair)
                for i in (1, 2):
                    row["comparisons"][f"{method}{i}"] = pair["comparisons"][f"single{i}_vs_chunked{i}"]
            paired.append(row)
    for name in specs:
        require(
            not active[name]
            and len(jobs[name]) == 107
            and len(cases[name]) == 12
            and len({pid for pid, _ in residents[name].values()}) == 4,
            f"Incomplete {label} {name} run",
        )
    check_sweep(cases["single"], "early1", "late1", length_orders=((SUFFIX,),) * 6)
    reports = {name: _deployment(jobs[name], cases[name], label) for name in specs}
    reasons = {f"{name}_{r}" for name, report in reports.items() for r in report["review_reasons"]}
    quality, timing, by_owner = {}, {}, {}
    for method, rows in cross.items():
        timing[method] = _stats(rows, rows[0]["arms"]["single1"]["timing"])
        for owner in sorted({r["owner"] for r in rows}):
            by_owner.setdefault(str(owner), {})[method] = _stats([r for r in rows if r["owner"] == owner], PRIMARY)
        for i in (1, 2):
            key = f"{method}{i}"
            pair = g59_verify._paired(rows, f"single{i}", f"chunked{i}")
            pair.pop("timing")
            quality[key] = pair
            if pair["output_mismatches"]:
                reasons.add(f"{method}_schedule_output_changed")
            if any(not all(row["comparisons"][key]["same_inputs"].values()) for row in paired):
                reasons.add("different_inputs")
    status = (
        "REVIEW"
        if reasons
        else "PASS"
        if all(r["status"] == f"{label}_PASS" for r in reports.values())
        else "CANDIDATE"
    )
    return dict(
        status=f"{label}_{status}",
        trials=sum(len(seq) for seq in jobs.values()),
        review_reasons=sorted(reasons),
        deployment_order=specs["single"]["deployment_order"],
        deployments=reports,
        timing=timing,
        by_owner=by_owner,
        quality=quality,
        paired=paired,
        delta="chunked_minus_single",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    report = verify(parser.parse_args().root)
    print(json.dumps(report, separators=(",", ":"), allow_nan=False))
    raise SystemExit(0 if report["status"].endswith("_PASS") else 1)
