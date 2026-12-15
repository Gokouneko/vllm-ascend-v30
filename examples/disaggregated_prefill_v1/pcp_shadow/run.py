# SPDX-License-Identifier: Apache-2.0
"""Start single-host 1P1D services, benchmark the PR #19884 proxy, then stop the services."""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
import os
import shlex
import shutil
import signal
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime
from pathlib import Path

from bench import benchmark, validate_workload, workload_args
from report import summarize

HERE = Path(__file__).resolve().parent
HOST = "127.0.0.1"
PROXY = HERE.parent / "decoder_append_prefill_proxy_server.py"


def parse():
    p = argparse.ArgumentParser(description=__doc__)
    workload_args(p)
    p.add_argument("--model", type=Path, required=True, help="Local Qwen3-1.7B model directory")
    p.add_argument(
        "--mode",
        choices=("smoke", "shadow", "ab", "all", "a", "b"),
        default="smoke",
        help="smoke: one diagnostic session. all: shadow then timed A/B.",
    )
    p.add_argument("--out", type=Path, help="New output directory (default: pcp-results/<time>-<mode>)")
    p.add_argument("--pairs", type=int, default=1, help="Service pairs in ab/all mode, alternating AB, BA, ...")
    p.add_argument("--p-device", type=int, default=8)
    p.add_argument("--d-device", type=int, default=9)
    p.add_argument("--port", type=int, default=19000, help="Proxy HTTP port. P and D use +1 and +2.")
    p.add_argument("--kv-port", type=int, default=36000, help="Prefiller KV base. Decoder uses +100.")
    p.add_argument("--connector", choices=("v1", "v2"), default="v1")
    p.add_argument("--budget", type=int, default=8192, help="Decoder max-num-batched-tokens. Prefiller stays at 8192.")
    p.add_argument("--async-scheduling", action="store_true")
    p.add_argument(
        "--serve-only", action="store_true", help="Keep one arm running until Ctrl+C for a separate bench.py"
    )
    p.add_argument("--startup-timeout", type=int, default=900)
    p.add_argument("--dry-run", action="store_true", help="Print commands without importing vLLM or starting services")
    p.set_defaults(sessions=None, rounds=None)
    a = p.parse_args()
    if a.sessions is None:
        a.sessions = 1 if a.mode == "smoke" else 4
    if a.rounds is None:
        a.rounds = 5 if a.mode in ("ab", "all") else 1
    a.model = a.model.expanduser().resolve()
    a.out = (a.out or Path("pcp-results") / f"{datetime.now():%Y%m%d-%H%M%S}-{a.mode}").expanduser().resolve()
    validate_workload(p, a)
    if min(a.p_device, a.d_device) < 0 or a.p_device == a.d_device:
        p.error("P and D need two distinct non-negative device IDs")
    if a.pairs < 1 or (a.mode not in ("ab", "all") and a.pairs != 1) or a.startup_timeout < 1 or a.budget < 64:
        p.error("Check --pairs (only ab/all), --startup-timeout and --budget (>=64)")
    if a.serve_only and a.mode in ("ab", "all"):
        p.error("Use --serve-only with a single arm (a, b, shadow or smoke)")
    if len(set(ports(a))) != 7 or min(ports(a)) < 1024 or max(ports(a)) > 65535:
        p.error("HTTP and KV ports must be disjoint within 1024..65535")
    if not a.dry_run and not (a.model / "config.json").is_file():
        p.error(f"Missing local model config: {a.model}/config.json")
    return a


def ports(a):
    return [a.port, a.port + 1, a.port + 2, a.kv_port, a.kv_port + 1, a.kv_port + 100, a.kv_port + 101]


def save(path, obj):
    path.write_text(json.dumps(obj, default=str, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def services(a, arm):
    """Return each service's command, visibility and readiness endpoint."""
    result = {}
    cli = shutil.which("vllm")
    for i, name in enumerate(("prefiller", "decoder")):
        port = a.port + 1 + i
        kv = dict(
            kv_connector=f"MooncakeConnector{a.connector.upper()}",
            kv_role="kv_consumer" if i else "kv_producer",
            kv_port=a.kv_port + 100 * i,
            engine_id=str(i),
            kv_connector_extra_config={
                "use_ascend_direct": True,
                "prefill": {"dp_size": 1, "tp_size": 1},
                "decode": {"dp_size": 1, "tp_size": 1},
            },
        )
        cmd = [
            *([sys.executable, str(Path(cli).absolute())] if cli else ["vllm"]),
            "serve",
            str(a.model),
            "--host",
            HOST,
            "--port",
            str(port),
            "--served-model-name",
            a.served_name,
            "--tensor-parallel-size",
            "1",
            "--data-parallel-size",
            "1",
            "--max-model-len",
            "24576",
            "--max-num-seqs",
            "64",
            "--max-num-batched-tokens",
            str(a.budget if i else 8192),
            "--block-size",
            "128",
            "--dtype",
            "bfloat16",
            "--enforce-eager",
            "--enable-prefix-caching",
            "--enable-chunked-prefill",
            "--seed",
            str(a.seed),
            "--async-scheduling" if a.async_scheduling else "--no-async-scheduling",
            "--kv-transfer-config",
            json.dumps(kv),
        ]
        if i and arm != "A":
            sched = {"decoder_append_prefill_enable": True, "decoder_append_pcp_shadow": arm == "S"}
            cmd += ["--additional-config", json.dumps({"scheduler_config": sched})]
        result[name] = (cmd, a.d_device if i else a.p_device, f"http://{HOST}:{port}/health")
    proxy = [
        sys.executable,
        str(PROXY),
        "--host",
        HOST,
        "--port",
        str(a.port),
        "--workers",
        "1",
        "--prefiller-hosts",
        HOST,
        "--prefiller-ports",
        str(a.port + 1),
        "--decoder-hosts",
        HOST,
        "--decoder-ports",
        str(a.port + 2),
        "--decoder-data-parallel-size",
        "1",
        "--session-affinity-ttl",
        "3600",
    ]
    if arm != "A":
        proxy += ["--enable-decoder-append-prefill"]
    result["proxy"] = (proxy, None, f"http://{HOST}:{a.port}/healthcheck")
    return result


def environment(device):
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    env["VLLM_LOGGING_LEVEL"] = "INFO"
    for key in ("NO_PROXY", "no_proxy"):
        env[key] = ",".join(filter(None, [env.get(key), "localhost", HOST, "0.0.0.0"]))
    if device is not None:
        env["ASCEND_RT_VISIBLE_DEVICES"] = str(device)
    return env


def check_ports(a):
    for port in ports(a):
        with socket.socket() as s:
            s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                s.bind((HOST if port in (a.port, a.port + 1, a.port + 2) else "0.0.0.0", port))
            except OSError as e:
                raise RuntimeError(f"Port {port} unavailable. Change --port or --kv-port.") from e


def wait_ready(processes, name, url, timeout, folder):
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        for service, proc in processes.items():
            if proc.poll() is not None:
                raise RuntimeError(f"{service} exited ({proc.returncode}). See {folder}/{service}.log")
        try:
            with opener.open(url, timeout=3) as response:
                if response.status == 200:
                    print(f"{name} ready at {url}", flush=True)
                    return
        except (OSError, urllib.error.URLError):
            pass
        time.sleep(1)
    raise TimeoutError(f"{url} not ready after {timeout}s. See {folder}/{name}.log")


def shutdown(processes):
    # start_new_session gives each service its own process group, including engine workers.
    for proc in reversed(list(processes.values())):
        with contextlib.suppress(ProcessLookupError):
            os.killpg(proc.pid, signal.SIGTERM)
    deadline = time.monotonic() + 25
    for proc in processes.values():
        with contextlib.suppress(subprocess.TimeoutExpired):
            proc.wait(timeout=max(0, deadline - time.monotonic()))
    for proc in processes.values():
        with contextlib.suppress(ProcessLookupError):
            os.killpg(proc.pid, signal.SIGKILL)
        proc.wait(timeout=10)


def run_arm(a, arm, pair, index):
    folder = a.out / f"{index:02d}-{arm}"
    plan = services(a, arm)
    print(f"\n{folder}", flush=True)
    for name, (cmd, device, _) in plan.items():
        prefix = f"ASCEND_RT_VISIBLE_DEVICES={device} " if device is not None else ""
        print(f"{name}: {prefix}{shlex.join(cmd)}", flush=True)
    if a.dry_run:
        return
    folder.mkdir()
    save(folder / "commands.json", plan)
    check_ports(a)
    processes = {}
    try:
        for name, (cmd, device, url) in plan.items():
            with (folder / f"{name}.log").open("wb") as log:
                processes[name] = subprocess.Popen(
                    cmd,
                    env=environment(device),
                    cwd=folder,
                    start_new_session=True,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                )
            save(folder / "pids.json", {k: v.pid for k, v in processes.items()})
            wait_ready(processes, name, url, a.startup_timeout, folder)
        if a.serve_only:
            print(f"Ready for bench.py --arm {arm} --url http://{HOST}:{a.port}. Ctrl+C to stop.", flush=True)
            while all(proc.poll() is None for proc in processes.values()):
                time.sleep(1)
            raise RuntimeError(f"A service exited. Inspect logs in {folder}")
        asyncio.run(benchmark(a, arm, f"http://{HOST}:{a.port}", folder, pair * a.rounds))
    finally:
        shutdown(processes)


def main():
    args = parse()
    if not args.dry_run:
        args.out.mkdir(parents=True, exist_ok=False)
        print("Results:", args.out, flush=True)
        config = vars(args).copy()
        if shutil.which("git"):
            config["commit"] = subprocess.run(
                ["git", "rev-parse", "HEAD"], cwd=HERE, capture_output=True, text=True
            ).stdout.strip()
        config["runtime"] = {
            k: os.getenv(k)
            for k in (
                "VLLM_USE_V2_MODEL_RUNNER",
                "VLLM_HOST_IP",
                "HCCL_IF_IP",
                "GLOO_SOCKET_IFNAME",
                "TP_SOCKET_IFNAME",
                "VLLM_VERSION",
            )
        }
        save(args.out / "config.json", config)
        if not shutil.which("vllm"):
            raise SystemExit("Missing vllm CLI in PATH. Activate the Ascend environment.")
        check = subprocess.run(
            [sys.executable, str(HERE / "check_env.py")],
            env=environment(args.d_device),
            cwd=args.out,
            timeout=args.startup_timeout,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            errors="replace",
        )
        print(check.stdout, flush=True)
        (args.out / "preflight.log").write_text(check.stdout)
        check.check_returncode()
    modes = {"smoke": "S", "shadow": "S", "a": "A", "b": "B", "ab": "AB", "all": "AB"}
    index = 0
    try:
        if args.mode == "all":
            index += 1
            run_arm(args, "S", 0, index)
            if not args.dry_run:
                shadow = summarize(args.out, preview=True)["shadow"]
                print(
                    f"Shadow matched={shadow['matched']} candidates={shadow['candidates']} "
                    f"with_peers={shadow['with_peers']}",
                    flush=True,
                )
                check_shadow(shadow)
        for pair in range(args.pairs):
            order = modes[args.mode]
            for arm in order[::-1] if pair % 2 else order:
                index += 1
                run_arm(args, arm, pair, index)
    finally:
        if not args.dry_run and not args.serve_only:
            report = summarize(args.out)
            print(f"Results: {args.out}/summary.json", flush=True)
    if args.dry_run:
        return
    if args.mode in ("ab", "all") and not report["comparison"]["valid"]:
        raise SystemExit("A/B pairing failed. Inspect summary.json.")
    if args.mode in ("smoke", "shadow", "all"):
        check_shadow(report["shadow"])
    if args.mode == "smoke" and not report["shadow"]["with_peers"]:
        raise SystemExit("No candidate with concurrent generation. Check shadow.observations and --budget.")
    (args.out / "SUCCESS").touch()


def check_shadow(shadow):
    if not shadow["matched"] or shadow["unmatched"]:
        raise SystemExit("Incomplete shadow logs. Check decoder.log, INFO level and request IDs.")


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    try:
        main()
    except KeyboardInterrupt:
        sys.exit(130)
