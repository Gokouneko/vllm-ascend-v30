# SPDX-License-Identifier: Apache-2.0
"""Verify both G5.36 runs from their trial directories, including actual ACLGraph hit counts."""

import argparse
import json
from pathlib import Path

import g5_verify
import g59_verify
import g534_stats
import g535_verify
import g536_stats
from g1_verify import require
from g2_verify import _read
from g5_plan import trial_dir, trials
from g5_sweeps import owner_sequences
from g536_config import (
    capture_sizes,
    configure_services,
    decoder_mode,
    four_streams_only,
    kv_bytes,
    memory_plan,
    record_owner_capacity,
    valid_memory_snapshot,
)


def check_receipt(folder, spec, trial):
    return validate_receipt(_read(folder / "g536.json"), spec, trial, folder.name)


def validate_receipt(row, spec, trial, name):
    """Apply the same replay checks to an original receipt and its copy in the summary."""
    mode, load = spec["g536_mode"], trial["background"]
    graph = mode == "graph"
    sizes = capture_sizes(four_streams_only(spec), spec.get("owner_loads"))
    sequences = owner_sequences(spec.get("owner_loads"))
    if record_owner_capacity(spec):
        require(
            graph
            and spec.get("g540_load") is True
            and row.get("max_num_seqs") == sequences
            and row.get("budget") == spec["budget"]
            and valid_memory_snapshot(row.get("npu_memory")),
            f"Wrong G5.40 owner memory or scheduler limits for {name}",
        )
    tokens = trial["suffix"]
    if spec.get("g539_chunked"):
        chunks = spec["chunks"]
        require(
            type(chunks) is int
            and chunks in (1, 2, 4)
            and trial["chunks"] == chunks
            and tokens == 8192
            and row.get("mixed_steps") == [load + tokens // chunks] * chunks,
            f"Missing or incorrect G5.39 mixed steps for {name}",
        )
        tokens //= chunks
    require(
        mode in ("eager", "graph")
        and row["mode"] == mode
        and row["effective_mode"] == ("FULL_DECODE_ONLY" if graph else "NONE")
        and row["captured"] == (sizes if graph else [])
        and row["index"] == trial["index"]
        and row["owner"] == trial["owner"]
        and row["background"] == load
        and load in sizes[::2]
        and type(row["prime_tokens"]) is int
        and row["prime_tokens"] == 1
        and row["mixed_tokens"] == load + tokens
        and row["reuse_tokens"] == 128,
        f"Wrong G5.36 execution mode, identity or eager boundaries for {name}",
    )
    # Both the steady background and the background plus one new decode must run.
    require(
        set(row["before"]) == {str(load)}
        and str(load + 1) in row["after"]
        and set(row["after"]) <= {str(load), str(load + 1)},
        f"Missing G5.36 pre/post decode shapes for {name}",
    )
    for segment in ("before", "after"):
        for counts in row[segment].values():
            require(
                type(counts["steps"]) is int
                and counts["steps"] > 0
                and type(counts["replays"]) is int
                and counts["replays"] == (counts["steps"] if graph else 0),
                f"Missing or unexpected G5.36 graph replay for {name}",
            )
    if spec.get("g539_chunked"):
        require(row["after"][str(load + 1)]["steps"] == 31, f"Wrong G5.39 append decode count for {name}")
    return row


def check_graph_services(folder, spec, jobs, *, worker, max_len):
    """Validate graph and eager service configurations, including eager-only helpers."""
    mode, order = spec["g536_mode"], spec["deployment_order"]
    threshold = 0
    if spec.get("g539_chunked"):
        from g526_plan import threshold as step_limit

        chunks = spec["chunks"]
        require(
            mode in ("graph", "eager")
            and chunks in (1, 2, 4)
            and folder.name == f"{mode}-{chunks}"
            and folder.name in order
            and spec["long_prefill_token_threshold"] == step_limit(chunks),
            "Wrong G5.39 deployment or step length",
        )
        threshold = step_limit(chunks)
    else:
        require(order == ["graph"] and mode == "graph", "Incomplete graph deployment")
    require(not (folder / "failure.json").exists(), "Deployment failed")
    g535_verify.check_checkpoint(spec)
    memory = spec["g536_memory"]
    require(memory == memory_plan(jobs, memory["hccl_mb"]), "Wrong memory profile")
    commands = _read(folder / "commands.json")
    p, device, _ = commands["prefiller"]
    require(
        device == spec["p_device"]
        and "--enforce-eager" in p
        and "--long-prefill-token-threshold" not in p
        and p[p.index("--max-model-len") + 1] == str(max_len)
        and p[p.index("--max-num-seqs") + 1] == "24"
        and p[p.index("--max-num-batched-tokens") + 1] == "8192",
        "Wrong prefiller",
    )
    for device in spec["devices"]:
        cmd, visible, _ = commands[f"d{device}"]

        def arg(name, cmd=cmd):
            require(cmd.count(name) == 1, f"Missing or repeated {name}")
            return cmd[cmd.index(name) + 1]

        graph = decoder_mode(mode, memory, device) == "graph"
        option = "--long-prefill-token-threshold"
        require(
            visible == device
            and arg("--worker-cls") == worker
            and arg("--kv-cache-memory-bytes") == str(kv_bytes(memory, device))
            and arg("--block-size") == "128"
            and arg("--max-num-batched-tokens") == str(spec["budget"])
            and arg("--max-num-seqs") == (str(owner_sequences(spec.get("owner_loads"))) if graph else "24")
            and arg("--max-model-len") == str(max_len)
            and (arg(option) == str(threshold) if threshold else option not in cmd)
            and "--enable-chunked-prefill" in cmd
            and "--enable-prefix-caching" in cmd
            and arg("--dtype") == "bfloat16"
            and "--no-async-scheduling" in cmd
            and json.loads(arg("--additional-config"))["scheduler_config"]["decoder_append_prefill_enable"] is True
            and ("--enforce-eager" in cmd) != graph
            and ("--compilation-config" in cmd) == graph,
            "Wrong D service, capacity or execution mode",
        )
        if graph:
            cfg = json.loads(arg("--compilation-config"))
            require(
                cfg["mode"] == 0
                and cfg["cudagraph_mode"] == "FULL_DECODE_ONLY"
                and cfg["decode_cudagraph_capture_request_sizes"]
                == capture_sizes(four_streams_only(spec), spec.get("owner_loads"))
                and cfg["prefill_cudagraph_capture_token_sizes"] == [],
                "Wrong graph config",
            )


def _plans(root):
    plans = {mode: _read(root / mode / "plan.json") for mode in ("eager", "graph")}
    services = {}
    for mode, spec in plans.items():
        folder = root / mode
        order = ["graph", "eager"] if spec.get("graph_first") else ["eager", "graph"]
        require(
            spec.get("g536_graph") is True
            and spec.get("g535_moe") is True
            and spec.get("g536_mode") == mode
            and spec.get("deployment_order") == order
            and not (folder / "failure.json").exists(),
            f"Invalid G5.36 {mode} run",
        )
        services[mode] = _read(folder / "commands.json")
    ignore = {"out", "nonce", "g536_mode"}
    first, second = plans.values()
    require(
        first["nonce"] != second["nonce"]
        and {k: v for k, v in first.items() if k not in ignore} == {k: v for k, v in second.items() if k not in ignore}
        and trials(first) == trials(second),
        "Mismatched G5.36 plans",
    )
    # Rebuild the graph commands from the archived eager deployment. This also
    # checks that model, memory budget, PR #19884 and all P/proxy options agree.
    commands = services["eager"]
    memory = first.get("g536_memory")
    require(
        first.get("g536_low_memory", False) is (memory is not None)
        and (memory is None or memory == memory_plan(trials(first), memory["hccl_mb"])),
        "Inconsistent G5.36 memory plan",
    )
    require(commands["prefiller"][1] == first["p_device"], "Wrong P device")
    for device in first["devices"]:
        cmd, visible, _ = commands[f"d{device}"]
        if memory:
            require(
                cmd.count("--kv-cache-memory-bytes") == 1
                and cmd[cmd.index("--kv-cache-memory-bytes") + 1] == str(kv_bytes(memory, device))
                and cmd[cmd.index("--block-size") + 1] == "128",
                "Wrong G5.36 decoder KV budget",
            )
        pos = cmd.index("--worker-cls") + 1
        require(
            visible == device and cmd[pos] == "g536_worker.G536Worker" and "--no-async-scheduling" in cmd,
            "Wrong D worker or scheduler",
        )
        cmd[pos] = "g5_worker.G5Worker"
    configure_services(commands, "graph", first.get("g535_smoke", False), memory)
    require(commands == services["graph"], "G5.36 service commands do not match")
    return plans


def _cross_checks(root, plans, deployments):
    # Re-read matched client records locally. A changed append answer can
    # invalidate the next turn even when both retrieval answers scored well.
    jobs = trials(plans["eager"])
    graph = {case["arms"]["native1"]["index"]: case for case in deployments["graph"]["cases"]}
    for case in deployments["eager"]["cases"]:
        other = graph[case["arms"]["native1"]["index"]]
        checks = {}
        for slot in g534_stats.SLOTS:
            data = []
            for mode, row in (("eager", case), ("graph", other)):
                arm = row["arms"][slot]
                job = jobs[arm["index"]]
                require(job["slot"] == slot and job["seed"] == case["seed"], "Cross-deployment trial order changed")
                folder = trial_dir(root / mode, job)
                _, _, turns = g5_verify.read_client(folder, plans[mode], job)
                data.append((arm, _read(folder / "worker.json"), turns))
            checks[slot] = g59_verify._compare(*data, match_tokens=True)
        other["vs_eager"] = checks


def verify(root):
    plans = _plans(root)
    smoke = plans["graph"].get("g535_smoke", False)
    label = "G536_SMOKE" if smoke else "G536"
    deployments, evidence = {}, {}
    for mode, spec in plans.items():
        folder = root / mode
        evidence[mode] = [check_receipt(trial_dir(folder, job), spec, job) for job in trials(spec)]
        deployments[mode] = g535_verify.verify(folder, g536=True)
    _cross_checks(root, plans, deployments)
    comparison = g536_stats.summarize(deployments["eager"], deployments["graph"])
    return dict(
        status=f"{label}_REVIEW",
        smoke=smoke,
        trials=sum(d["trials"] for d in deployments.values()),
        deployment_order=plans["graph"]["deployment_order"],
        gpu_memory_utilization=plans["graph"].get("gpu_memory_utilization"),
        **({"memory": plans["graph"]["g536_memory"]} if plans["graph"].get("g536_low_memory") else {}),
        execution=evidence,
        comparison=comparison,
        deployments=deployments,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    print(json.dumps(verify(parser.parse_args().root), separators=(",", ":"), allow_nan=False))
    raise SystemExit(1)  # Same REVIEW convention as run_g536.sh.
