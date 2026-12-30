# SPDX-License-Identifier: Apache-2.0
"""Reconstruct G5.41 curves from a run directory or a transferred summary without NPUs."""

import argparse
import json
import re
from pathlib import Path

import g541_client
import g541_stats
from g1_verify import digest, require
from g2_verify import _read
from g535_model import EXPECTED, MOE, WEIGHT_BYTES
from g536_config import BLOCK_BYTES, HCCL_MB
from g541_plan import MAX_SEQS, MODEL_LEN, MODES, OUTPUT, PROMPT, decoder_limits, measured_loads, trials
from g541_receipt import DISCARD, SAMPLES, STEPS, validate_receipt

PROFILE = ("loads", "smoke", "d_device", "p_device", "kv_blocks", "hccl_mb", "checkpoint")
WORKLOAD = dict(
    prompt_tokens=PROMPT,
    output_tokens=OUTPUT,
    max_model_len=MODEL_LEN,
    max_num_seqs=MAX_SEQS,
    discarded_full_steps=DISCARD,
    measured_intervals=SAMPLES - 1,
    appends=0,
    pcp=False,
)


def _workload(spec):
    limits = decoder_limits(spec["loads"])
    workload = dict(WORKLOAD, max_num_seqs=limits.max_seqs)
    if limits.max_seqs > MAX_SEQS:
        workload.update(prefiller_max_num_seqs=MAX_SEQS, decoder_token_budget=limits.budget)
    return workload


def _profile(spec):
    checkpoint = spec["checkpoint"]
    require(
        all(checkpoint.get(k) == v for k, v in EXPECTED.items())
        and checkpoint["dtype"] == "bfloat16"
        and checkpoint["tp"] == 1
        and checkpoint["expert_parallel"] is False
        and checkpoint["weight_bytes"] == WEIGHT_BYTES
        and checkpoint["kv_bytes_per_token"] == MOE.kv_bytes_per_token
        and re.fullmatch("[0-9a-f]{64}", checkpoint["config_sha256"]),
        "G5.41 requires the verified Qwen3-30B-A3B BF16 checkpoint",
    )
    measured_loads(spec["loads"], spec["smoke"])
    limits = decoder_limits(spec["loads"])
    require(
        spec["kv_blocks"] == limits.kv_blocks
        and spec.get("budget", limits.budget) == limits.budget
        and 0 < spec["hccl_mb"] <= HCCL_MB
        and spec["d_device"] != spec["p_device"]
        and min(spec["d_device"], spec["p_device"]) >= 0,
        "Wrong G5.41 resources",
    )
    return {key: spec[key] for key in PROFILE}


def check_services(spec, commands):
    """Bind the curve to the actual pair of services and the unpadded decode shapes."""
    require(set(commands) == {"prefiller", "decoder", "proxy"}, "Expected a single P/D pair")

    def value(cmd, name):
        require(cmd.count(name) == 1, f"Missing or repeated service option {name}")
        return cmd[cmd.index(name) + 1]

    limits = decoder_limits(spec["loads"])
    for name, offset, device in (("prefiller", 1, spec["p_device"]), ("decoder", 2, spec["d_device"])):
        cmd, actual, _ = commands[name]
        require(
            actual == device
            and value(cmd, "serve") == str(spec["model"])
            and value(cmd, "--port") == str(spec["port"] + offset)
            and value(cmd, "--dtype") == "bfloat16"
            and value(cmd, "--tensor-parallel-size") == value(cmd, "--data-parallel-size") == "1"
            and value(cmd, "--max-num-seqs") == str(limits.max_seqs if name == "decoder" else MAX_SEQS)
            and value(cmd, "--max-model-len") == str(MODEL_LEN)
            and value(cmd, "--max-num-batched-tokens") == (str(limits.budget) if name == "decoder" else "8192")
            and value(cmd, "--block-size") == "128"
            and "--no-async-scheduling" in cmd
            and "--async-scheduling" not in cmd
            and "--enable-expert-parallel" not in cmd,
            f"Unexpected G5.41 service on {name}",
        )
        graph = name == "decoder" and spec["mode"] == "graph"
        require(
            ("--enforce-eager" in cmd) is (not graph) and ("--compilation-config" in cmd) is graph,
            "Wrong G5.41 graph policy",
        )
        if name == "decoder":
            require(
                value(cmd, "--worker-cls") == "g541_worker.G541Worker"
                and value(cmd, "--kv-cache-memory-bytes") == str(limits.kv_blocks * BLOCK_BYTES),
                "Wrong G5.41 decoder Worker or KV reservation",
            )
        if graph:
            require(
                json.loads(value(cmd, "--compilation-config"))
                == dict(
                    mode=0,
                    cudagraph_mode="FULL_DECODE_ONLY",
                    decode_cudagraph_capture_request_sizes=spec["loads"],
                    prefill_cudagraph_capture_token_sizes=[],
                ),
                "Wrong G5.41 graph captures",
            )
    proxy = commands["proxy"][0]
    require(
        [value(proxy, k) for k in ("--port", "--prefiller-ports", "--decoder-ports")]
        == [str(spec["port"] + i) for i in range(3)],
        "Wrong G5.41 proxy endpoints",
    )


def read_trial(spec, trial, folder):
    receipt = _read(folder / "worker.json")
    window = validate_receipt(receipt, spec, trial)
    client = g541_client.evidence(spec, trial, folder, window)
    # The transferred summary contains no raw text, token IDs, or HTTP/engine identifiers.
    receipt["ids"] = [digest(engine_id) for engine_id in receipt["ids"]]
    return dict(**trial, **client, times_ns=window["times_ns"], replays=window["replays"], worker=receipt)


def _score(spec, rows):
    jobs = trials(spec)
    require(len(rows) == len(jobs), "Incomplete G5.41 run")
    for trial, row in zip(jobs, rows):
        load = trial["load"]
        require(all(row[k] == v for k, v in trial.items()), "Changed G5.41 seed, load or trial order")
        # Identities have already been checked against the local SSE logs.
        # Recheck all positions, prompt hashes, clock ticks and graph executions.
        raw = row["worker"]
        window = validate_receipt(raw, spec, trial)
        require(
            all(re.fullmatch("[0-9a-f]{64}", s) for s in raw["ids"])
            and row["times_ns"] == window["times_ns"]
            and row["replays"] == window["replays"]
            and row["prompt_hashes"] == raw["prompts"]
            and len(row["output_hashes"]) == load
            and all(re.fullmatch("[0-9a-f]{64}", s) for s in row["output_hashes"])
            and 0 <= row["merged_streams"] <= load
            and (row["client_p95_ms"] is None) == bool(row["merged_streams"])
            and (row["client_tpot_ms"] is not None or row["merged_streams"]),
            "Invalid G5.41 timing or stream summary",
        )
    return g541_stats.summarize(rows, loads=spec["loads"], smoke=spec["smoke"])


def verify_mode(root, mode):
    base, folder = _read(root / "plan.json"), root / mode
    spec = _read(folder / "plan.json")
    require(
        mode in MODES
        and mode in base["modes"]
        and spec["mode"] == mode
        and _profile(spec) == _profile(base)
        and all(spec[k] == base[k] for k in ("model", "port", "kv_port", "seed")),
        "Inconsistent G5.41 deployment",
    )
    check_services(spec, _read(folder / "commands.json"))
    rows = [read_trial(spec, t, folder / f"{t['index']:03d}") for t in trials(spec)]
    return dict(rows=rows, stats=_score(spec, rows))


def verify(root):
    spec = _read(root / "plan.json")
    modes = spec["modes"]
    require(modes in (list(MODES), ["graph"], ["eager"]), "Invalid G5.41 mode order")
    deployments = {mode: verify_mode(root, mode) for mode in modes}
    return dict(
        status="G541_SMOKE_REVIEW" if spec["smoke"] else "G541_REVIEW",
        workload=_workload(spec),
        profile=_profile(spec),
        smoke=spec["smoke"],
        modes=modes,
        loads=measured_loads(spec["loads"], spec["smoke"]),
        trials=len(trials(spec)) * len(modes),
        deployments=deployments,
    )


def review(report):
    """Recompute the statistics from the compact worker clocks and the paired trial inputs."""
    spec = _profile(report["profile"])
    modes = report["modes"]
    require(
        report["workload"] == _workload(spec)
        and modes in (list(MODES), ["graph"], ["eager"])
        and set(report["deployments"]) == set(modes)
        and report["smoke"] is spec["smoke"]
        and report["status"] == ("G541_SMOKE_REVIEW" if spec["smoke"] else "G541_REVIEW")
        and report["loads"] == measured_loads(spec["loads"], spec["smoke"])
        and report["trials"] == len(trials(spec)) * len(modes),
        "Incomplete G5.41 summary",
    )
    for mode in modes:
        block = report["deployments"][mode]
        stats = _score(dict(spec, mode=mode), block["rows"])
        require(stats == block["stats"], f"G5.41 {mode} results disagree with the clocks")
    return report


def render(mode, block, out):
    print(mode.upper(), flush=True)
    workers = [r["worker"] for r in block["rows"]]
    if "npu_memory" in workers[0]:
        free = min(w["npu_memory"]["free_bytes"] for w in workers)
        peak = max(w["npu_memory"]["peak_allocated_bytes"] for w in workers)
        offset = max(max(w["positions"][0]) - PROMPT for w in workers)
        print(
            f"D memory after sampling: min free={free / 2**20:.1f} MiB, "
            f"worker peak allocated={peak / 2**20:.1f} MiB, "
            f"max decode steps before full batch={offset}/{OUTPUT - 1 - STEPS}"
        )
    print(g541_stats.table(block["stats"]), flush=True)
    if out is not None:
        for path in g541_stats.write_outputs(out, block["stats"], mode):
            print(path)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Trial root or decompressed summary.json")
    parser.add_argument("--out", type=Path, help="Create a new directory for CSV, SVG and the verified report")
    args = parser.parse_args(argv)
    report = review(verify(args.source) if args.source.is_dir() else _read(args.source))
    if args.out:
        args.out.mkdir(parents=True, exist_ok=False)
        (args.out / "summary.json").write_text(json.dumps(report, allow_nan=False, separators=(",", ":")) + "\n")
    for mode in report["modes"]:
        render(mode, report["deployments"][mode], args.out)
    print(report["status"])


if __name__ == "__main__":
    main()
