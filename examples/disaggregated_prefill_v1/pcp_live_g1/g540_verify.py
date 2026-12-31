# SPDX-License-Identifier: Apache-2.0
"""Rebuild the G5.40 matrix from request logs, decode admissions and PCP receipts."""

import argparse
import json
from functools import partial
from pathlib import Path

import g59_inputs
import g534_verify
import g538_verify
import g540_stats
from g1_verify import digest, require
from g2_verify import _read
from g5_plan import trial_dir
from g513_verify import verify_repeats
from g536_config import decode_loads
from g540_client import evidence
from g540_probe import verify_probe


def check_helpers(folder, spec, trial, append):
    streams = evidence(folder, spec, trial, append)
    devices = [d for d in spec["devices"] if d != trial["owner"]] if trial["helper_load"] else []
    require(
        set(folder.glob("g540-*.json")) == {folder / f"g540-{d}.json" for d in devices},
        "Missing or unexpected G5.40 helper decode receipts",
    )
    probes = [verify_probe(folder, trial, d, [r for r in streams if r["device"] == d]) for d in devices]
    if probes and trial["mode"] == "C":
        trace = _read(folder / "worker.json")["g516"]
        require(
            all(p["start_ns"] < trace["logits_ready_ns"] and p["resume_ns"] > trace["mixed_start_ns"] for p in probes),
            "G5.40 helper handoff outside the owner mixed step",
        )
    for row in streams:
        # ID binding was checked against the original worker and SSE logs.
        del row["request_id"], row["response_id"]
    return dict(
        helper_streams=streams,
        helper_probes=probes,
        append_window_ns=[append["send_ns"], append["first_ns"]],
    )


def _observe(root, spec, pool, trial, residents, active, task):
    data, traces = g534_verify._observe(root, spec, pool, trial, residents, active, task)
    data[0].update(check_helpers(trial_dir(root, trial), spec, trial, data[2]["append"]))
    if spec.get("fixed_reuse") or spec.get("answer_reuse"):
        result, _, turns = data
        prompt = turns["reuse"]["prompt_ids"]
        end = 8192 + trial["suffix"]
        require(
            result["readback"]["reuse_hit"] == end
            and prompt[:end] == turns["append"]["prompt_ids"]
            and prompt[end:]
            == g59_inputs.reuse_reply(spec["model"], task, turns["append"]["output_ids"]) + task["reuse"]
            and len(prompt) == end + 128,
            "G5.40 controlled reuse requires the full append KV and the pinned follow-up",
        )
        # Preserve the original generation diagnostic, but score leakage only on
        # the bytes actually sent after the cached prompt in this control.
        result.update(
            append_emitted_reuse_answer=result["reuse_leaked"],
            reuse_leaked=g59_inputs.contains_answer(spec["model"], prompt[end:], task["answers"]["reuse"]),
            reuse_prompt_sha256=digest(prompt),
        )
        if spec.get("answer_reuse"):
            result["answer_reuse"] = True
    return data, traces


def _details(spec, group, task, data, comparisons):
    load = group[0]["helper_load"]
    require(all(t["helper_load"] == load for t in group), "Mixed per-helper loads in G5.40")
    details = g538_verify._details(spec, group, task, data, comparisons)
    if comparisons and group[0]["suffix"] == 8192 and group[0]["background"] == 8:
        # Match the earlier four-stream history digest without exporting prompt or output tokens.
        turns = data["native1"][2]
        prime = turns["prime"]
        require(len(turns["bg"]) == 8, "Expected eight background streams")
        details["history_and_first4_background_sha256"] = digest(
            [prime["prompt_ids"], prime["output_ids"], *[r["prompt_ids"] for r in turns["bg"][:4]]]
        )
    return dict(details, helper_load=load)


def verify(root):
    folder = root / "graph"
    spec = _read(folder / "plan.json")
    require(spec.get("g540_load") is True, "Expected a G5.40 archive")
    limit, receipts = g538_verify.graph_receipts(folder, spec)
    smoke = spec.get("g535_smoke", False)
    lengths, loads = spec["lengths"], spec["helper_loads"]
    owner_loads = list(decode_loads(smoke, spec.get("owner_loads")))
    report = verify_repeats(
        folder,
        "G540_SMOKE" if smoke else "G540",
        _observe,
        plan_flag="g540_load",
        summarize=partial(
            g540_stats.summarize,
            lengths=lengths,
            helper_loads=loads,
            owner_loads=owner_loads,
            fixed_reuse=spec.get("fixed_reuse", False),
            answer_reuse=spec.get("answer_reuse", False),
            seed_base=spec["seed"],
        ),
        case_details=_details,
        expected_cases=len(lengths) * len(loads) * len(owner_loads) * (1 if smoke else 6),
        expected_groups=1,
    )
    if spec.get("g540_match_3h"):
        report["g540_match_3h"] = True
    if spec.get("g540_reverse_arms"):
        report["g540_reverse_arms"] = True
    report.update(
        checkpoint=spec["g535_checkpoint"],
        memory=spec["g536_memory"],
        execution=receipts,
        smoke=smoke,
        lengths=lengths,
        helper_loads=loads,
        owner_loads=owner_loads,
        max_model_len=limit,
        budget=spec["budget"],
        gpu_memory_utilization=spec["gpu_memory_utilization"],
    )
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="Run directory containing graph/")
    print(json.dumps(verify(parser.parse_args().root), separators=(",", ":"), allow_nan=False))
    raise SystemExit(1)  # REVIEW matches the launcher.
