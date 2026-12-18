# SPDX-License-Identifier: Apache-2.0
"""Compare PCP=1 and PCP=2 in independent offline vLLM engines on the same fresh prompts."""

from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
from pathlib import Path

from native_plan import LENGTHS, digest, prompt, settings

HERE = Path(__file__).resolve().parent


def write(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def request(llm, sampler, folder, pcp, length):
    ids = prompt(length)
    folder.mkdir()
    ranks = llm.collective_rpc("native_begin", args=(str(folder), pcp, length), timeout=120)
    if sorted(ranks) != list(range(pcp)):
        raise RuntimeError(f"Missing native workers at start: {ranks}")
    outputs = llm.generate([{"prompt_token_ids": ids.copy()}], sampler, use_tqdm=False)
    ranks = llm.collective_rpc("native_end", timeout=120)
    if sorted(ranks) != list(range(pcp)):
        raise RuntimeError(f"Missing native workers at end: {ranks}")
    (output,) = outputs
    (sequence,) = output.outputs
    (token,) = sequence.token_ids
    if not output.finished or list(output.prompt_token_ids) != ids or getattr(output, "num_cached_tokens", 0):
        raise ValueError("Expected one uncached full prompt and one greedy token")
    write(folder / "result.json", dict(prompt_sha256=digest(ids), token=int(token)))


def engine(model, out, pcp):
    # Only import the platform after the parent has set each fresh process's visible devices.
    import torch
    import vllm
    from vllm import LLM, SamplingParams

    import vllm_ascend

    folder = out / f"pcp{pcp}"
    folder.mkdir()
    config = settings(model, pcp)
    write(
        folder / "engine.json",
        dict(
            config=config,
            devices=os.environ["ASCEND_RT_VISIBLE_DEVICES"],
            versions={m.__name__: getattr(m, "__version__", "unknown") for m in (torch, vllm, vllm_ascend)},
        ),
    )
    llm = LLM(**config)
    try:
        sampler = SamplingParams(temperature=0.0, max_tokens=1, ignore_eos=True, detokenize=False)
        for repeat in range(2):
            for length in LENGTHS:
                print(f"Native PCP={pcp}, prefill={length}, repeat={repeat + 1}", flush=True)
                request(llm, sampler, folder / f"{length}-{repeat}", pcp, length)
    finally:
        llm.llm_engine.engine_core.shutdown()


def run_arm(args, pcp):
    devices = ",".join(map(str, args.devices[:pcp]))
    cmd = [
        sys.executable,
        str(HERE / "launch_native.py"),
        "--model",
        str(args.model),
        "--out",
        str(args.out),
        "--engine",
        str(pcp),
    ]
    env = os.environ.copy()
    env.update(ASCEND_RT_VISIBLE_DEVICES=devices, VLLM_WORKER_MULTIPROC_METHOD="spawn", PYTHONUNBUFFERED="1")
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(HERE), env.get("PYTHONPATH")]))
    log = args.out / f"pcp{pcp}.log"
    print(f"PCP={pcp} devices={devices} log={log}", flush=True)
    if args.dry_run:
        print(json.dumps(settings(args.model, pcp)))
        return
    with log.open("x") as stream:
        proc = subprocess.Popen(cmd, env=env, stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            status = proc.wait(timeout=args.timeout)
        except (KeyboardInterrupt, subprocess.TimeoutExpired):
            # Only terminate the dedicated process group launched for this arm.
            if proc.poll() is None:
                os.killpg(proc.pid, signal.SIGTERM)
                try:
                    proc.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid, signal.SIGKILL)
                    proc.wait()
            raise
    if status:
        raise RuntimeError(f"PCP={pcp} exited with {status}. Check {log}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--devices", type=int, nargs=2, default=[8, 9])
    parser.add_argument("--timeout", type=int, default=1800, help="Seconds per engine including startup")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--engine", type=int, choices=(1, 2), help=argparse.SUPPRESS)
    args = parser.parse_args()
    args.model, args.out = args.model.resolve(), args.out.resolve()
    if args.engine:
        engine(args.model, args.out, args.engine)
        return 0
    if not 0 <= args.devices[0] < args.devices[1] or args.timeout <= 0:
        parser.error("Choose two distinct increasing NPU IDs and a positive timeout")
    print(f"Native PCP=1/2, lengths={LENGTHS}, two repeats per arm, 12 single-step requests")
    if args.dry_run:
        for pcp in (1, 2):
            run_arm(args, pcp)
        return 0

    from native_verify import evaluate

    if args.out.exists() or not (args.model / "config.json").is_file():
        parser.error("Choose a new output directory and a local Qwen3-1.7B model directory")
    config = json.loads((args.model / "config.json").read_text())
    if (
        config.get("model_type"),
        config.get("num_hidden_layers"),
        config.get("hidden_size"),
        config.get("num_key_value_heads"),
        config.get("head_dim", 128),
        config.get("num_attention_heads"),
    ) != ("qwen3", 28, 2048, 8, 128, 16) or config.get("quantization_config"):
        parser.error("Expected unquantized Qwen3-1.7B")
    revision = HERE / "REVISION"
    args.out.mkdir(parents=True)
    try:
        write(
            args.out / "plan.json",
            dict(
                model=str(args.model),
                devices=args.devices,
                vocab_size=config["vocab_size"],
                revision=revision.read_text().strip() if revision.exists() else "checkout",
            ),
        )
        for pcp in (1, 2):
            run_arm(args, pcp)
        summary = evaluate(args.out)
    except Exception as exc:
        write(args.out / "summary.json", dict(status="NATIVE_FAIL", error=f"{type(exc).__name__}: {exc}"))
        raise
    write(args.out / "summary.json", summary)
    print(summary["status"], args.out / "summary.json")
    return 1 if summary["status"] == "NATIVE_REVIEW" else 0


if __name__ == "__main__":
    raise SystemExit(main())
