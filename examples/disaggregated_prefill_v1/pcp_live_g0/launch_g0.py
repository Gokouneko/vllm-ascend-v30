# SPDX-License-Identifier: Apache-2.0
"""Attach a diagnostic worker to the decoder of the installed PR #19884 smoke test."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path

from live_link import save

HERE = Path(__file__).resolve().parent
DEFAULT_EXP = "/vllm-workspace/vllm-ascend/examples/disaggregated_prefill_v1/pcp_shadow"


def config():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--exp-dir", type=Path, default=Path(DEFAULT_EXP))
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True, help="Must not exist")
    p.add_argument("--p-device", type=int, default=8)
    p.add_argument("--d-device", type=int, default=9)
    p.add_argument("--helper-device", type=int, required=True)
    p.add_argument("--link-port", type=int, default=29587)
    p.add_argument("--port", type=int, default=19000)
    p.add_argument("--kv-port", type=int, default=36000)
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args()
    devices = {a.p_device, a.d_device, a.helper_device}
    if len(devices) != 3 or min(devices) < 0:
        p.error("Choose three different visible NPU IDs")
    a.exp_dir = a.exp_dir.expanduser().resolve()
    a.out = a.out.expanduser().resolve()
    for part in ["run.py", "bench.py", "report.py", "check_env.py"]:
        if not (a.exp_dir / part).is_file():
            p.error(f"Missing {part} in {a.exp_dir}. Supply the working pcp_shadow directory.")
    if not 1024 <= a.link_port <= 65535:
        p.error("Invalid --link-port")
    return a


def helper_cmd(a):
    return [sys.executable, str(HERE / "live_link.py"), str(a.out / "g0"), str(a.link_port)]


async def with_helper(a, measured):
    folder = a.out / "g0"
    folder.mkdir()
    env = dict(os.environ, ASCEND_RT_VISIBLE_DEVICES=str(a.helper_device), PYTHONUNBUFFERED="1")
    for key in ("WORLD_SIZE", "RANK", "LOCAL_RANK", "MASTER_ADDR", "MASTER_PORT", "LOCAL_WORLD_SIZE"):
        env.pop(key, None)
    with (folder / "helper.log").open("wb") as log:
        peer = subprocess.Popen(helper_cmd(a), env=env, stdout=log, stderr=subprocess.STDOUT)
        try:
            deadline = time.monotonic() + 150
            while not (folder / "ready.json").exists():
                if peer.poll() is not None or time.monotonic() > deadline:
                    raise RuntimeError("H could not initialize. See g0/helper.log")
                await asyncio.sleep(0.2)
            save(folder / "armed.json", {"port": a.link_port})
            result = await measured()
            if not (folder / "worker.json").is_file():
                raise RuntimeError("Missing D worker result. Inspect --worker-cls support and 01-S/decoder.log")
            if peer.wait(timeout=30) != 0:
                raise RuntimeError("H did not finish successfully. See g0/helper.log")
            return result
        finally:
            if peer.poll() is None:
                peer.terminate()
                try:
                    peer.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    peer.kill()
                    peer.wait()


def read(path):
    return json.loads(path.read_text())


def verify(a):
    folder = a.out / "g0"
    worker = read(folder / "worker.json")
    helper = read(folder / "helper.json")
    observations = read(a.out / "summary.json")["shadow"]["observations"]
    if not (a.out / "SUCCESS").exists() or len(observations) != 1:
        raise RuntimeError("Expected one successful smoke observation")
    obs = observations[0]
    expected = dict(
        round=1,
        reason="candidate",
        local_hit=8192,
        start=8192,
        prompt=12288,
        scheduled=4096,
        block=128,
        would_owner=2048,
        would_helper=2048,
    )
    if any(obs[k] != v for k, v in expected.items()) or obs["generating_peers"] < 1:
        raise RuntimeError(f"Unexpected scheduler record: {obs}")
    rows = [json.loads(line) for line in (a.out / "01-S" / "requests.jsonl").read_text().splitlines() if line.strip()]
    appends = [r for r in rows if r["round"] == 1 and r["role"] == "append"]
    if len(appends) != 1:
        raise RuntimeError("Expected exactly one measured append")
    row = appends[0]
    if not row["ok"] or row["final_route"] != "decoder_local" or row["n_tokens"] != 32 or row["admission_fallback"]:
        raise RuntimeError("The measured local append did not complete")
    ids = [row["request_id"], row.get("response_id")]
    if row["request_id"] != obs["request_id"] or not any(i and i in worker["request"] for i in ids):
        raise RuntimeError("Worker, scheduler and client do not identify the same request")
    state = worker["before"]
    if not state == worker["during"] == worker["after"] or state["visible"] != str(a.d_device):
        raise RuntimeError("Unexpected D topology or identity change")
    if helper["visible"] != str(a.helper_device) or helper["pid"] == state["pid"]:
        raise RuntimeError("Unexpected helper identity")
    if worker["received_mib"] != 224 or helper["received_mib"] != 224 or worker["scheduled"] != 4096:
        raise RuntimeError("Wrong link size or scheduled length")
    proof = dict(
        status="G0_LINK_ONLY_PASS",
        split=False,
        helper_model=False,
        synthetic_mib_each_way=224,
        observation=obs,
        worker=worker,
        helper=helper,
        output_sha256=row["output_sha256"],
    )
    save(a.out / "G0_PASS.json", proof)


def main():
    a = config()
    sys.path.insert(0, str(a.exp_dir))
    import bench
    import run

    if a.link_port in run.ports(a):
        raise SystemExit("Choose a separate --link-port")
    if not a.dry_run:
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", a.link_port))
    base_services, base_env, base_round = run.services, run.environment, bench.one_round

    def services(args, arm):
        plan = base_services(args, arm)
        plan["decoder"][0].extend(["--worker-cls", "live_worker.LiveWorker"])
        return plan

    def environment(device):
        env = base_env(device)
        if device == a.d_device:
            env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(HERE), env.get("PYTHONPATH")]))
        return env

    async def one_round(client, args, arm, number, seed, handle):
        async def original():
            return await base_round(client, args, arm, number, seed, handle)

        if number == 1:
            return await with_helper(a, original)
        return await original()

    # Process-local adaptations only. Use the site's working preflight and proxy.
    run.services, run.environment, bench.one_round = services, environment, one_round
    sys.argv = [
        str(a.exp_dir / "run.py"),
        "--mode",
        "smoke",
        "--model",
        str(a.model),
        "--out",
        str(a.out),
        "--p-device",
        str(a.p_device),
        "--d-device",
        str(a.d_device),
        "--port",
        str(a.port),
        "--kv-port",
        str(a.kv_port),
        "--prefix",
        "8192",
        "--suffix",
        "4096",
        "--background",
        "8",
        "--sessions",
        "1",
        "--rounds",
        "1",
        "--budget",
        "8192",
        "--connector",
        "v1",
        "--timeout",
        "300",
    ]
    if a.dry_run:
        sys.argv.append("--dry-run")
    print("Helper during measured round:", a.helper_device, helper_cmd(a), flush=True)
    run.main()
    if not a.dry_run:
        verify(a)
        print("G0_LINK_ONLY_PASS. No real split or performance measurement.", a.out / "G0_PASS.json")


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    main()
