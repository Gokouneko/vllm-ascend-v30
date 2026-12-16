# SPDX-License-Identifier: Apache-2.0
"""Run two local references and one split on fresh PR #19884 services."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import random
import shlex
import shutil
import signal
import socket
import subprocess
import sys
import time
import uuid
from pathlib import Path

HERE = Path(__file__).resolve().parent
SITE = Path("/vllm-workspace/vllm-ascend/examples/disaggregated_prefill_v1/pcp_shadow")
OUTPUT = 32
MODES = ("B1", "B2", "C")


def parse(argv=None, *, replay=False):
    p = argparse.ArgumentParser(description="Replay layer 0 on the native PR #19884 decoder." if replay else __doc__)
    p.add_argument("--exp-dir", type=Path, help="Working pcp_shadow directory in the container")
    p.add_argument("--model", type=Path, required=True, help="Local Qwen3-1.7B directory")
    p.add_argument("--out", type=Path, required=True, help="New results directory")
    p.add_argument("--p-device", type=int, default=8)
    p.add_argument("--d-device", type=int, default=9)
    p.add_argument("--helper-device", type=int, required=not replay, help="H for split C. With G1.1, adds B2 and C.")
    p.add_argument("--port", type=int, default=19000)
    p.add_argument("--kv-port", type=int, default=36000)
    p.add_argument("--link-port", type=int, help="D/H rendezvous port (default 29587 with --helper-device)")
    p.add_argument("--seed", type=int, default=19884)
    p.add_argument("--startup-timeout", type=int, default=900, help="Seconds per service")
    p.add_argument("--timeout", type=int, default=600, help="Seconds per streamed turn")
    p.add_argument("--dry-run", action="store_true", help="Print commands without creating output or using an NPU")
    p.set_defaults(connector="v1", budget=8192, served_name="qwen", async_scheduling=False)
    a = p.parse_args(argv)
    if a.exp_dir is None:
        a.exp_dir = HERE.parent / "pcp_shadow" if a.dry_run and not SITE.exists() else SITE
    a.exp_dir = a.exp_dir.expanduser().resolve()
    a.model = a.model.expanduser().resolve()
    a.out = a.out.expanduser().resolve()
    devices = [a.p_device, a.d_device]
    if a.helper_device is not None:
        devices.append(a.helper_device)
        if a.link_port is None:
            a.link_port = 29587
    elif a.link_port is not None:
        p.error("--link-port needs --helper-device")
    if len(set(devices)) != len(devices) or min(devices) < 0:
        p.error(f"Choose {len(devices)} distinct non-negative NPU IDs")
    if min(a.startup_timeout, a.timeout, a.seed) < 1:
        p.error("Timeouts and seed must be positive")
    if not a.dry_run and not (a.model / "config.json").is_file():
        p.error(f"Missing {a.model}/config.json")
    for part in ("run.py", "bench.py", "report.py", "check_env.py"):
        if not (a.exp_dir / part).is_file():
            p.error(f"Missing {part} under --exp-dir {a.exp_dir}")
    # Resolve modules against the same installation used by the G0 run.
    sys.path.insert(0, str(a.exp_dir))
    import run

    ports = list(run.ports(a))
    if a.link_port is not None:
        ports.append(a.link_port)
    if len(set(ports)) != len(ports) or min(ports) < 1024 or max(ports) > 65535:
        p.error("Choose disjoint HTTP, KV and link ports in 1024..65535")
    return a


def service_plan(a, mode, folder, *, worker_cls=None):
    import run

    services = run.services(a, "S")
    services["decoder"][0].extend(["--worker-cls", worker_cls or "g1_worker.G1Worker"])
    if mode == "C":
        cmd = [
            sys.executable,
            str(HERE / "g1_helper.py"),
            "--model",
            str(a.model),
            "--folder",
            str(folder),
            "--port",
            str(a.link_port),
        ]
        services["helper"] = (cmd, a.helper_device, None)
    return services


async def turns(a, mode, folder, client):
    """Keep one pinned session. Only the middle request is armed for G1."""
    from bench import digest, read_stream

    rng = random.Random(a.seed)
    session = f"g1-{mode}-{uuid.uuid4().hex}"
    rows = []
    prompt = []
    with (folder / "requests.jsonl").open("x") as log:
        # The last sampled token in the first turn has no KV yet. The third turn
        # reuses complete 128-token blocks and includes all 32 generated tokens.
        for number, (turn, length) in enumerate([("prime", 8192 + 1 - OUTPUT), ("append", 12288), ("reuse", 12416)], 1):
            prompt = prompt + [rng.randrange(1000, 30000) for _ in range(length - len(prompt))]
            rid = f"{session}-{turn}"
            headers = {"X-Request-Id": rid, "X-Session-ID": session}
            payload = dict(
                model=a.served_name,
                prompt=prompt,
                temperature=0,
                ignore_eos=True,
                n=1,
                return_token_ids=True,
                add_special_tokens=False,
                stream=True,
                stream_options={"include_usage": True},
                max_tokens=OUTPUT,
            )
            row = dict(
                mode=mode,
                arm="S",
                round=number,
                seed=a.seed,
                turn=turn,
                role="warm" if number == 1 else "append",
                session=session,
                request_id=rid,
                response_id=None,
                prompt_tokens=len(prompt),
                prompt_ids=prompt,
                prompt_sha256=digest(prompt),
                output_ids=[],
                n_tokens=0,
                chunks=[],
                ok=False,
                initial_route=None,
                final_route=None,
                admission_fallback=None,
                first_ns=None,
                done_ns=None,
            )
            if turn == "append":
                temp = folder / "armed.tmp"
                temp.write_text(
                    json.dumps(
                        dict(mode=mode, port=a.link_port, model=str(a.model), prompt_sha256=row["prompt_sha256"])
                    )
                )
                temp.replace(folder / "armed.json")
            try:
                await asyncio.wait_for(read_stream(client, payload, headers, row, row["output_ids"]), timeout=a.timeout)
                if number > 1 and (row["final_route"] != "decoder_local" or row["admission_fallback"]):
                    raise RuntimeError("Local prefix miss or fallback")
                row["ok"] = True
            except Exception as exc:
                row["error"] = f"{type(exc).__name__}: {exc}"[:512]
                raise RuntimeError(f"{mode}/{turn} failed. See {folder}/requests.jsonl") from exc
            finally:
                row["output_sha256"] = digest(row["output_ids"])
                log.write(json.dumps(row) + "\n")
                log.flush()
            print(f"{mode}/{turn}: {length} prompt, {row['n_tokens']} output, {row['final_route']}", flush=True)
            prompt = prompt + row["output_ids"]
            rows.append(row)
    return rows


async def benchmark(a, mode, folder):
    import httpx

    async with httpx.AsyncClient(base_url=f"http://127.0.0.1:{a.port}", trust_env=False, timeout=a.timeout) as client:
        return await turns(a, mode, folder, client)


def check_shadow(folder, rows):
    import run
    from report import read_shadow

    observations = read_shadow(folder / "decoder.log", rows)
    run.save(folder / "shadow.json", observations)
    by_request = {obs["request_id"]: obs for obs in observations}
    for row, hit, length in zip(rows[1:], [8192, 12288], [4096, 128]):
        obs = by_request.get(row["request_id"], {})
        expected = dict(local_hit=hit, start=hit, prompt=hit + length, scheduled=length, generating_peers=0, block=128)
        if length == 4096:
            expected.update(reason="candidate", would_owner=2048, would_helper=2048)
        if any(obs.get(k) != v for k, v in expected.items()):
            raise RuntimeError(f"{row['turn']} did not match {expected}. Inspect {folder}/shadow.json")


def wait_helper(processes, timeout, folder):
    deadline = time.monotonic() + timeout
    while True:
        for name, proc in processes.items():
            if proc.poll() is not None:
                raise RuntimeError(f"{name} exited ({proc.returncode}). See {folder}/{name}.log")
        if (folder / "ready.json").is_file():
            print(f"helper ready in {folder}", flush=True)
            return
        if time.monotonic() >= deadline:
            raise TimeoutError(f"Helper startup timeout. See {folder}/helper.log")
        time.sleep(0.5)


def run_mode(a, mode, *, worker_cls=None):
    import run

    folder = a.out / mode
    plan = service_plan(a, mode, folder, worker_cls=worker_cls)
    print(f"\n{mode}  {folder}", flush=True)
    for name, (cmd, device, _) in plan.items():
        print(f"{name} device={device} {shlex.join(cmd)}", flush=True)
    if a.dry_run:
        return
    folder.mkdir()
    run.save(folder / "commands.json", plan)
    run.check_ports(a)
    if mode == "C":
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", a.link_port))
    processes = {}
    try:
        for name, (cmd, device, url) in plan.items():
            env = run.environment(device)
            if name in ("decoder", "helper"):
                env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(HERE), env.get("PYTHONPATH")]))
            if name == "helper":
                for key in ("WORLD_SIZE", "RANK", "LOCAL_RANK", "MASTER_ADDR", "MASTER_PORT", "LOCAL_WORLD_SIZE"):
                    env.pop(key, None)
            with (folder / f"{name}.log").open("wb") as log:
                processes[name] = subprocess.Popen(
                    cmd, env=env, cwd=folder, stdout=log, stderr=subprocess.STDOUT, start_new_session=True
                )
            run.save(folder / "pids.json", {k: v.pid for k, v in processes.items()})
            if name == "helper":
                wait_helper(processes, a.startup_timeout, folder)
            else:
                run.wait_ready(processes, name, url, a.startup_timeout, folder)
        rows = asyncio.run(benchmark(a, mode, folder))
        if not (folder / "worker.json").is_file():
            raise RuntimeError(f"No G1 worker evidence. See {folder}/decoder.log")
        if mode == "C":
            if processes["helper"].wait(timeout=a.timeout) != 0 or not (folder / "helper.json").is_file():
                raise RuntimeError(f"Helper did not finish. See {folder}/helper.log")
    finally:
        run.shutdown(processes)
    check_shadow(folder, rows)


def create_output(a):
    if not shutil.which("vllm"):
        raise SystemExit("Activate the Ascend environment containing vllm")
    a.out.mkdir(parents=True, exist_ok=False)


def preflight(a):
    import run

    run.save(a.out / "config.json", vars(a))
    with (a.out / "preflight.log").open("wb") as log:
        result = subprocess.run(
            [sys.executable, str(a.exp_dir / "check_env.py")],
            cwd=a.out,
            env=run.environment(a.d_device),
            stdout=log,
            stderr=subprocess.STDOUT,
            timeout=a.startup_timeout,
        )
    if result.returncode:
        raise SystemExit(f"Preflight failed. See {a.out}/preflight.log")


def main(argv=None):
    a = parse(argv)
    import run

    print("One session per run, no background. 8161 → 12288 → 12416 prompt tokens. 32 greedy outputs each.")
    if not a.dry_run:
        create_output(a)
        preflight(a)
    for mode in MODES:
        try:
            run_mode(a, mode)
        except Exception as exc:
            if not a.dry_run:
                folder = a.out / mode
                traces = {}
                for name in ("skipped", "entry", "ready", "open", "worker", "helper", "shadow"):
                    path = folder / f"{name}.json"
                    if path.is_file():
                        traces[name] = json.loads(path.read_text())
                run.save(
                    a.out / "report.json",
                    dict(status="G1_FAIL", mode=mode, error=f"{type(exc).__name__}: {exc}", diagnostics=traces),
                )
            raise
    if not a.dry_run:
        from g1_verify import verify

        result = verify(a.out)
        run.save(a.out / "report.json", result)
        print(f"{result['status']}  {a.out}/report.json")
        if result["status"] != "G1_PASS":
            raise SystemExit(1)
        (a.out / "SUCCESS").touch()


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    try:
        main()
    except KeyboardInterrupt:
        sys.exit(130)
