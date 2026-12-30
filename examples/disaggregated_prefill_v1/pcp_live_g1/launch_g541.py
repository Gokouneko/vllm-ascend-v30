# SPDX-License-Identifier: Apache-2.0
"""Measure pure decode on a Qwen3-30B-A3B P/D pair, with no append or PCP traffic."""

import argparse
import asyncio
import os
import shlex
import signal
import subprocess
import sys
import uuid
from pathlib import Path

import g535_model
import g541_client
import g541_verify
import launch_g1
from g1_verify import require
from g5_plan import save
from g5_sweeps import CONTROL_SEED
from g518_results import result_files
from g536_config import BLOCK_BYTES, HCCL_MB, configure_decode_graph
from g536_failure import _worker
from g541_plan import HIGH_BASELINE, HIGH_LOADS, LOADS, MODEL_LEN, MODES, decoder_limits, measured_loads, trials


def parse(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True, help="Local Qwen3-30B-A3B BF16 checkpoint")
    parser.add_argument("--out", type=Path, required=True, help="New output directory")
    parser.add_argument("--exp-dir", type=Path, help="Existing PR #19884 pcp_shadow directory")
    parser.add_argument("--p-device", type=int, default=14)
    parser.add_argument("--d-device", type=int, default=11)
    parser.add_argument("--port", type=int, default=19100)
    parser.add_argument("--kv-port", type=int, default=37000)
    parser.add_argument("--startup-timeout", type=int, default=900)
    parser.add_argument("--timeout", type=int, default=300)
    parser.add_argument("--mode", choices=(*MODES, "both"), default="both", help="Default: graph, then eager")
    levels = parser.add_mutually_exclusive_group()
    levels.add_argument(
        "--loads",
        type=lambda s: [int(n) for n in s.split(",")],
        default=list(LOADS),
        help=f"Increasing decode concurrency levels, starting at 1, at most {HIGH_LOADS[-1]}",
    )
    levels.add_argument(
        "--high-load",
        type=int,
        choices=HIGH_LOADS,
        help="Repeat 1/4/16/24 streams and extend to the selected concurrency on D",
    )
    parser.add_argument("--smoke", action="store_true", help="Test three levels with the full capture plan")
    parser.add_argument("--dry-run", action="store_true", help="Preview deployments without starting any services")
    parser.set_defaults(seed=CONTROL_SEED, connector="v1", served_name="qwen", async_scheduling=False)
    a = parser.parse_args(argv)
    if a.high_load is not None:
        a.loads = [n for n in (*HIGH_BASELINE, *HIGH_LOADS) if n <= a.high_load]
    a.out = a.out.expanduser().resolve()
    a.model = a.model.expanduser().resolve()
    here = launch_g1.HERE.parent / "pcp_shadow"
    a.exp_dir = (a.exp_dir or (here if here.is_dir() else launch_g1.SITE)).expanduser().resolve()
    for part in ("run.py", "bench.py", "report.py", "check_env.py"):
        if not (a.exp_dir / part).is_file():
            parser.error(f"Missing {part} in {a.exp_dir}. Set EXP to the installed pcp_shadow directory")
    sys.path.insert(0, str(a.exp_dir))
    import run

    try:
        a.hccl_mb = min(HCCL_MB, int(os.getenv("HCCL_BUFFSIZE", str(HCCL_MB))))
        require(min(a.hccl_mb, a.startup_timeout, a.timeout) > 0, "Timeouts and HCCL_BUFFSIZE must be positive")
        require(min(a.p_device, a.d_device) >= 0 and a.p_device != a.d_device, "Choose separate P and D devices")
        ports = run.ports(a)
        require(len(set(ports)) == 7 and 1024 <= min(ports) <= max(ports) <= 65535, "Invalid or overlapping ports")
        measured_loads(a.loads, a.smoke)
        limits = decoder_limits(a.loads)
        a.budget, a.kv_blocks = limits.budget, limits.kv_blocks
        if not a.dry_run or (a.model / "config.json").is_file():
            a.checkpoint = g535_model.inspect_model(a.model)
    except (OSError, KeyError, TypeError, ValueError) as exc:
        parser.error(str(exc))
    return a


def services(a, mode):
    import run

    commands = run.services(a, "S")
    g535_model.configure_services(commands, 0.975, max_len=MODEL_LEN)
    cmd = commands["decoder"][0]
    cmd[cmd.index("--max-num-seqs") + 1] = str(decoder_limits(a.loads).max_seqs)
    cmd.extend(["--worker-cls", "g541_worker.G541Worker", "--kv-cache-memory-bytes", str(a.kv_blocks * BLOCK_BYTES)])
    if mode == "graph":
        configure_decode_graph(cmd, a.loads)
    return commands


def deploy(a, mode, folder, state):
    import run

    spec = dict(vars(a), mode=mode, nonce=uuid.uuid4().hex)
    commands = services(a, mode)
    jobs = trials(spec)
    label = "G541_SMOKE" if a.smoke else "G541"
    sizes = a.loads if mode == "graph" else []
    print(
        f"{label} mode={mode} P{a.p_device} D{a.d_device} loads={measured_loads(a.loads, a.smoke)} "
        f"trials={len(jobs)} captures={sizes} D_KV_blocks={a.kv_blocks} HCCL_MB={a.hccl_mb} "
        f"D_max_seqs={decoder_limits(a.loads).max_seqs} D_budget={a.budget} "
        f"D_KV_MiB={a.kv_blocks * BLOCK_BYTES // (1 << 20)}",
        flush=True,
    )
    g541_verify.check_services(spec, commands)
    if a.dry_run:
        for name, (cmd, device, _) in commands.items():
            print(f"{name} device={device} {shlex.join(cmd)}")
        return

    folder.mkdir()
    save(folder / "plan.json", spec)
    save(folder / "commands.json", commands)
    state.update(mode=mode, stage="ports", current=None)
    run.check_ports(a)
    processes = {}
    try:
        for name, (cmd, device, url) in commands.items():
            state["stage"] = f"startup/{name}"
            env = run.environment(device)
            cwd = folder
            if name == "decoder":
                cwd = folder / name
                cwd.mkdir()
                env["HCCL_BUFFSIZE"] = str(a.hccl_mb)
                env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(launch_g1.HERE), env.get("PYTHONPATH")]))
            with (folder / f"{name}.log").open("wb") as log:
                processes[name] = subprocess.Popen(
                    cmd, cwd=cwd, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True
                )
            save(folder / "pids.json", {k: v.pid for k, v in processes.items()})
            run.wait_ready(processes, name, url, a.startup_timeout, folder)
        for trial in jobs:
            state.update(stage="decode", current=trial)
            path = folder / f"{trial['index']:03d}"
            path.mkdir()
            save(folder / "current.json", trial)
            print(
                f"{label} {mode} {trial['index'] + 1}/{len(jobs)} load={trial['load']} "
                f"seed={trial['seed']} warmup={trial['warmup']}",
                flush=True,
            )
            asyncio.run(g541_client.benchmark(spec, trial, path))
            state["stage"] = "receipt"
            g541_verify.read_trial(spec, trial, path)
    finally:
        run.shutdown(processes)


def main(argv=None):
    a = parse(argv)
    modes = list(MODES) if a.mode == "both" else [a.mode]
    label = "G541_SMOKE" if a.smoke else "G541"
    total = len(trials(vars(a))) * len(modes)
    print(f"{label} modes={modes} total_trials={total} output={a.out}", flush=True)
    if a.dry_run:
        for mode in modes:
            deploy(a, mode, a.out / mode, {})
        return 0

    launch_g1.create_output(a)
    state = dict(stage="preflight", completed=[])
    save(a.out / "plan.json", dict(vars(a), modes=modes))
    try:
        signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
        launch_g1.preflight(a)
        for mode in modes:
            deploy(a, mode, a.out / mode, state)
            state.update(stage="verify", current=None)
            block = g541_verify.verify_mode(a.out, mode)
            save(a.out / mode / "summary.json", block, compact=True)
            g541_verify.render(mode, block, a.out)
            state["completed"].append(mode)
        state["stage"] = "summary"
        report = g541_verify.review(g541_verify.verify(a.out))
        save(a.out / "summary.json", report, compact=True)
        for path in result_files(a.out, stage=label.lower()):
            print(path)
    except (Exception, KeyboardInterrupt, SystemExit) as exc:
        failure = dict(
            status=f"{label}_FAIL",
            error_type=type(exc).__name__,
            loads=a.loads,
            decoder=decoder_limits(a.loads)._asdict(),
            **state,
        )
        if "mode" in state:
            folder = a.out / state["mode"]
            failure["workers"] = [
                _worker(folder / f"{name}.log", d, name)
                for name, d in (("decoder", a.d_device), ("prefiller", a.p_device))
            ]
        save(a.out / "summary.json", failure)
        save(a.out / "failure.json", dict(**failure, error=str(exc)))
        raise
    print(report["status"], a.out / "summary.json")
    return 1  # Match the other diagnostic REVIEW launchers.


if __name__ == "__main__":
    raise SystemExit(main())
