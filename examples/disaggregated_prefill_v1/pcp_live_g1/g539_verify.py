# SPDX-License-Identifier: Apache-2.0
"""Verify each physical mixed step and pair one logical 8192-token append across deployments."""

import argparse
import json
from itertools import groupby
from pathlib import Path

import g59_inputs
import g526_metrics
import g539_stats
from g1_verify import digest, require
from g2_verify import _read
from g5_plan import trial_dir, trials
from g513_plan import ABBA, BAAB
from g513_verify import PAIRS
from g526_evidence import inspect_trial
from g526_plan import SUFFIX
from g536_config import configure_services, four_streams_only
from g536_verify import check_graph_services, check_receipt
from g538_plan import model_len
from g539_plan import order_for


def _commands(folder, spec):
    """Normalize only the two treatment variables before comparing service commands."""
    commands = _read(folder / "commands.json")
    option = "--long-prefill-token-threshold"
    for device in spec["devices"]:
        cmd = commands[f"d{device}"][0]
        if option in cmd:
            i = cmd.index(option)
            del cmd[i : i + 2]
        if spec["g536_mode"] == "eager":
            cmd[cmd.index("--worker-cls") + 1] = "g5_worker.G5Worker"
    if spec["g536_mode"] == "eager":
        configure_services(commands, "graph", four_streams_only(spec), spec["g536_memory"])
    return commands


def _plans(root):
    # graph-1 is mandatory even if the user ran the largest chunk count first.
    first = _read(root / "graph-1" / "plan.json")
    order = order_for(first["schedules"], first["with_eager"])
    ignore = {"out", "nonce", "g536_mode", "chunks", "long_prefill_token_threshold"}
    limit = model_len([SUFFIX])
    require(
        first.get("g539_chunked") is True
        and first["g538_max_len"] == limit == first["g535_checkpoint"]["checked_max_len"]
        and {p.parent.name for p in root.glob("*/plan.json")} == set(order),
        "G5.39 needs a complete set of deployments with matching context capacity",
    )
    plans, salts = {}, set()
    reference = None
    for name in order:
        folder = root / name
        spec = _read(folder / "plan.json")
        jobs = trials(spec)
        check_graph_services(folder, spec, jobs, worker="g536_worker.G536Worker", max_len=limit)
        current = ({k: v for k, v in spec.items() if k not in ignore}, _commands(folder, spec))
        require(reference is None or reference == current, "G5.39 plans or service options differ")
        require(spec["nonce"] and spec["nonce"] not in salts, "Reused G5.39 cache salt")
        salts.add(spec["nonce"])
        reference = current
        plans[name] = (spec, jobs)
    return first, plans


def _case(spec, trial, data, task):
    order = {ABBA: "ABBA", BAAB: "BAAB"}.get(tuple(data)[:-1])
    require(order and tuple(data)[-1] == "audit", "Missing G5.39 timing block or KV audit")
    return dict(
        mode=spec["g536_mode"],
        chunks=spec["chunks"],
        suffix=trial["suffix"],
        iteration=trial["iteration"],
        seed=trial["seed"],
        background=trial["background"],
        owner=trial["owner"],
        order=order,
        arms={slot: row[0] for slot, row in data.items()},
        comparisons={f"{x}_vs_{y}": g526_metrics.compare(data[x], data[y], spec["model"], task) for x, y in PAIRS},
    )


def _deployment(folder, spec, jobs):
    active, residents, receipts, cases = {}, {}, [], []
    # Retain raw tokens only for one matched block. Transfer hashes to compare across deployments.
    for _, group in groupby(jobs, key=lambda t: (t["iteration"], t["owner"], t["background"])):
        block = list(group)
        first = block[0]
        timed = not first["warmup"] and first["variant"] != "drain"
        data = {}
        if timed:
            task = g59_inputs.for_run(spec, first["seed"], SUFFIX)
        for t in block:
            receipts.append(check_receipt(trial_dir(folder, t), spec, t))
            record, turns, evidence = inspect_trial(folder, spec, t, residents, active)
            if not timed:
                continue
            arm = g526_metrics.measure(spec, t, record, turns, evidence, task)
            arm.update(
                inputs_sha256=digest(
                    [
                        turns["prime"]["prompt_ids"],
                        turns["prime"]["output_ids"],
                        turns["append"]["prompt_ids"],
                        *[r["prompt_ids"] for r in turns["bg"]],
                    ]
                ),
                reuse_prompt_sha256=digest(turns["reuse"]["prompt_ids"]),
                outputs_sha256=dict(
                    append=digest(turns["append"]["output_ids"]),
                    reuse=digest(turns["reuse"]["output_ids"]),
                    bg=[digest(r["output_ids"]) for r in turns["bg"]],
                ),
            )
            data[t["slot"]] = (arm, record, turns, evidence["starts"])
        if timed:
            cases.append(_case(spec, first, data, task))
    require(not active and len({pid for pid, _ in residents.values()}) == 4, "Incomplete G5.39 group lifetime")
    return cases, receipts


def verify(root):
    first, plans = _plans(root)
    smoke = first.get("g535_smoke", False)
    four_streams = first.get("g539_four_streams", False)
    cases, execution = [], {}
    for name, (spec, jobs) in plans.items():
        blocks, execution[name] = _deployment(root / name, spec, jobs)
        cases.extend(blocks)
    return dict(
        **g539_stats.summarize(cases, "G539_SMOKE" if smoke else "G539", four_streams=four_streams),
        smoke=smoke,
        g539_four_streams=four_streams,
        schedules=first["schedules"],
        with_eager=first["with_eager"],
        deployment_order=list(plans),
        trials=sum(map(len, execution.values())),
        execution=execution,
        devices=first["devices"],
        p_device=first["p_device"],
        checkpoint=first["g535_checkpoint"],
        memory=first["g536_memory"],
        max_model_len=first["g538_max_len"],
        budget=first["budget"],
        gpu_memory_utilization=first["gpu_memory_utilization"],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="Run directory with all G5.39 deployment folders")
    print(json.dumps(verify(parser.parse_args().root), separators=(",", ":"), allow_nan=False))
    raise SystemExit(1)  # REVIEW is diagnostic.
