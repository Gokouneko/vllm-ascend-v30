# SPDX-License-Identifier: Apache-2.0
"""Rebuild G5.37 from raw SSE streams, scheduler actions, group traffic and ACLGraph receipts."""

import argparse
import json
from math import isfinite
from pathlib import Path
from statistics import mean

import g537_audit
import g537_stats
from g1_verify import require
from g2_verify import _check_shadow, _read
from g5_plan import resolve, topology, trial_dir, trials
from g5_verify import check_step
from g51_verify import _residency
from g510_verify import _links
from g514_verify import _transport
from g535_verify import check_checkpoint
from g536_config import capture_sizes, decoder_mode, kv_bytes, memory_plan
from g536_verify import check_receipt
from g537_plan import APPEND_OUTPUT, BG_INPUT, BG_OUTPUT


def _services(folder, spec, jobs):
    require(
        spec["deployment_order"] == ["graph"]
        and spec["g536_mode"] == "graph"
        and not (folder / "failure.json").exists(),
        "Incomplete G5.37 graph deployment",
    )
    check_checkpoint(spec)
    memory = spec["g536_memory"]
    require(memory == memory_plan(jobs, memory["hccl_mb"]), "Wrong G5.37 memory profile")
    commands = _read(folder / "commands.json")
    p, device, _ = commands["prefiller"]
    require(device == spec["p_device"] and "--enforce-eager" in p, "Wrong G5.37 prefiller")
    for device in spec["devices"]:
        cmd, visible, _ = commands[f"d{device}"]

        def arg(name, cmd=cmd):
            require(cmd.count(name) == 1, f"Missing or repeated {name}")
            return cmd[cmd.index(name) + 1]

        graph = decoder_mode("graph", memory, device) == "graph"
        require(
            visible == device
            and arg("--worker-cls") == "g537_worker.G537Worker"
            and arg("--kv-cache-memory-bytes") == str(kv_bytes(memory, device))
            and arg("--block-size") == "128"
            and arg("--max-num-batched-tokens") == "8192"
            and arg("--dtype") == "bfloat16"
            and "--no-async-scheduling" in cmd
            and json.loads(arg("--additional-config"))["scheduler_config"]["decoder_append_prefill_enable"] is True
            and ("--enforce-eager" in cmd) != graph
            and ("--compilation-config" in cmd) == graph,
            "Wrong G5.37 D service, capacity or execution mode",
        )
        if graph:
            cfg = json.loads(arg("--compilation-config"))
            require(
                cfg["mode"] == 0
                and cfg["cudagraph_mode"] == "FULL_DECODE_ONLY"
                and cfg["decode_cudagraph_capture_request_sizes"] == capture_sizes(spec.get("g535_smoke", False))
                and cfg["prefill_cudagraph_capture_token_sizes"] == [],
                "Wrong G5.37 graph config",
            )


def _readback(worker, trial):
    trace = worker["g512"]
    audit, pcp = trial["prefix_audit"], trial["mode"] == "C"
    expected = 96 if audit else 0
    require(
        trace["check"] == ("batched" if audit else "no_readback" if pcp else "native")
        and trace["retained_tensors"] == trace["checked_tensors"] == expected
        and trace.get("reference_storage") == ("cpu" if audit else "none" if pcp else None)
        and worker["kv_checked"] is audit,
        "Missing G5.37 KV readback evidence",
    )
    if pcp:
        _transport(trace["transport"], trial, True)
    else:
        require("transport" not in trace, "Native G5.37 unexpectedly transferred prefix")
    return expected


def verify_trial(root, spec, trial, *, residents=None, active=None):
    folder = trial_dir(root, trial)
    k, load = trial["injections"], trial["background"]
    require(set(folder.glob("event-*")) == {folder / f"event-{i:02d}" for i in range(k)}, "Wrong G5.37 event count")
    prime, bg, appends, reuse, quality = g537_audit.validate(folder, spec, trial)
    timing = g537_stats.measure(bg, appends)
    route = resolve(topology(spec), trial, 4096)
    for device in route.order[1:]:
        _transport(_read(folder / f"warm-{device}.json")["transport"], trial, False)
    shadow = _read(folder / "shadow.json")
    by_id = {r["request_id"]: r for r in shadow}
    require(len(shadow) == len(by_id) == k + 1, "Missing scheduler decisions")
    previous, warm, mixed, checked = -1, None, [], []
    for i, append in enumerate(appends):
        target = folder / f"event-{i:02d}"
        turns = dict(prime=prime, bg=bg, append=append, reuse=reuse)
        observation = by_id[append["request_id"]]
        _check_shadow([observation, by_id[reuse["request_id"]]], turns)
        require(observation["step"] > previous, "Reordered G5.37 append steps")
        previous = observation["step"]
        check_step(
            folder, dict(spec, background=load), trial, [prime, *bg, append, reuse], turns, step_folder=target, branch=i
        )
        worker = _read(target / "worker.json")
        if residents is not None:
            _residency(target, route, residents)
        checked.append(_readback(worker, trial))
        clocks = worker["g512"]
        pair = (clocks["warm_start_ns"], clocks["warm_end_ns"])
        require(pair[0] <= pair[1] and (warm is None or pair == warm), "Expected one shared prefix preparation")
        warm = pair
        mixed.append(worker["mixed_ms"])
        require(isfinite(mixed[-1]) and mixed[-1] > 0, "Invalid G5.37 mixed time")
    last = folder / f"event-{k - 1:02d}"
    if active is not None:
        _links(last, trial, route, _read(last / "worker.json"), active)
    graph = check_receipt(last, spec, trial)
    require(graph["after"][str(load + 1)]["replays"] == (APPEND_OUTPUT - 1) * k, "Unexpected G5.37 decode replay count")
    timing.update(mixed_ms=mean(mixed), warm_ms=(warm[1] - warm[0]) / 1e6)
    record = {
        name: trial[name] for name in ("index", "mode", "background", "injections", "seed", "owner", "slot", "warmup")
    }
    record.update(timing=timing, mixed_by_event_ms=mixed, checked_tensors=checked, graph=graph, **quality)
    return record, None


def verify(root):
    folder = root / "graph"
    spec = _read(folder / "plan.json")
    jobs = trials(spec)
    _services(folder, spec, jobs)
    active, residents = {}, {}
    rows = [verify_trial(folder, spec, t, residents=residents, active=active)[0] for t in jobs]
    require(not active and len({pid for pid, _ in residents.values()}) == 4, "Incomplete resident group lifecycle")
    smoke = spec.get("g535_smoke", False)
    comparison = g537_stats.summarize(rows)
    return dict(
        status="G537_SMOKE_REVIEW" if smoke else "G537_REVIEW",
        smoke=smoke,
        trials=len(rows),
        total_appends=sum(t["injections"] for t in jobs),
        groups_closed=1,
        memory=spec["g536_memory"],
        checkpoint=spec["g535_checkpoint"],
        background_input=BG_INPUT,
        background_output=BG_OUTPUT,
        append_output=APPEND_OUTPUT,
        comparison=comparison,
        rows=rows,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    print(json.dumps(verify(parser.parse_args().root), separators=(",", ":"), allow_nan=False))
    raise SystemExit(1)
