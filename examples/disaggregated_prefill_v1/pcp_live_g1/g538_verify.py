# SPDX-License-Identifier: Apache-2.0
"""Recompute native and PCP4 TPOT curves from the single G5.38 graph deployment."""

import argparse
import json
from functools import partial
from pathlib import Path

import g520_verify
import g534_verify
import g538_stats
from g1_verify import digest, require
from g2_verify import _read
from g5_plan import trial_dir, trials
from g513_verify import verify_repeats
from g535_model import MAX_LEN
from g536_verify import check_graph_services, check_receipt
from g538_plan import model_len


def _details(spec, group, task, data, comparisons):
    details = g520_verify._details(spec, group, task, data, comparisons)
    if comparisons:
        # Within a case, the comparison records already check the actual prompts.
        # Also bind the generated prime and background across all five lengths.
        turns = data["native1"][2]
        prime = turns["prime"]
        details["history_and_background_sha256"] = digest(
            [prime["prompt_ids"], prime["output_ids"], *[r["prompt_ids"] for r in turns["bg"]]]
        )
    return details


def graph_receipts(folder, spec):
    jobs = trials(spec)
    limit = model_len(spec["lengths"])
    require(
        spec["g538_max_len"] == limit == spec["g535_checkpoint"].get("checked_max_len", MAX_LEN),
        "Missing G5.38 context capacity check",
    )
    check_graph_services(folder, spec, jobs, worker="g536_worker.G536Worker", max_len=limit)
    receipts = []
    for trial in jobs:
        graph = check_receipt(trial_dir(folder, trial), spec, trial)
        require(
            graph["after"][str(trial["background"] + 1)]["replays"] == 31,
            "Expected all 31 append decode steps to replay",
        )
        receipts.append(graph)
    return limit, receipts


def verify(root):
    folder = root / "graph"
    spec = _read(folder / "plan.json")
    require(
        spec.get("g538_sweep") is True and not spec.get("g539_chunked") and not spec.get("g540_load"),
        "Expected a G5.38 plan",
    )
    limit, receipts = graph_receipts(folder, spec)
    smoke = spec.get("g535_smoke", False)
    four_streams = spec.get("g538_four_streams", False)
    single_owner = spec.get("g538_single_owner", False)
    owners = 1 if smoke or four_streams or single_owner else 2
    loads = 1 if smoke or four_streams else 2
    report = verify_repeats(
        folder,
        "G538_SMOKE" if smoke else "G538",
        g534_verify._observe,
        plan_flag="g538_sweep",
        summarize=partial(g538_stats.summarize, four_streams=four_streams, single_owner=single_owner),
        case_details=_details,
        expected_cases=len(spec["lengths"]) * owners * loads * (1 if smoke else 6),
        expected_groups=1,
    )
    report.update(
        checkpoint=spec["g535_checkpoint"],
        memory=spec["g536_memory"],
        smoke=smoke,
        g538_four_streams=four_streams,
        g538_single_owner=single_owner,
        execution=receipts,
        lengths=spec["lengths"],
        max_model_len=limit,
        budget=spec["budget"],
        gpu_memory_utilization=spec["gpu_memory_utilization"],
    )
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="Run directory containing graph/")
    print(json.dumps(verify(parser.parse_args().root), separators=(",", ":"), allow_nan=False))
    raise SystemExit(1)  # REVIEW is diagnostic, as in run_g538.sh.
