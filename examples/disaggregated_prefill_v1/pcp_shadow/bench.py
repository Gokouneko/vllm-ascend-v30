# SPDX-License-Identifier: Apache-2.0
"""Stream deterministic two-turn sessions through the PR #19884 proxy."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import random
import time
import uuid
from collections import Counter
from pathlib import Path


def workload_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--rounds", type=int, default=1, help="Measured rounds per service start (plus one warmup)")
    parser.add_argument("--seed", type=int, default=19884)
    parser.add_argument("--prefix", type=int, default=8192, help="Target reusable context C")
    parser.add_argument("--suffix", type=int, default=2048, help="Target uncached length U")
    parser.add_argument("--background", type=int, default=8)
    parser.add_argument("--sessions", type=int, default=1, help="Concurrent two-turn sessions")
    parser.add_argument("--bg-output", type=int, default=512)
    parser.add_argument("--turn-output", type=int, default=32)
    parser.add_argument("--timeout", type=int, default=300, help="Seconds per request or background readiness barrier")
    parser.add_argument("--served-name", default="qwen")


def validate_workload(parser, args) -> None:
    if min(args.rounds, args.background, args.sessions, args.timeout) < 1 or args.seed < 1:
        parser.error("rounds, background, sessions, timeout and seed must be positive")
    if args.background + args.sessions > 64:
        parser.error("background + sessions must fit the 64-sequence limit")
    if args.bg_output <= 32 or args.turn_output < 2 or args.turn_output > args.prefix:
        parser.error("require bg-output > 32 and 2 <= turn-output <= prefix")
    if (
        min(args.prefix, args.suffix) <= 0
        or max(args.prefix + args.suffix + args.turn_output, 256 + args.bg_output) > 24576
    ):
        parser.error("prefix/suffix must be positive and prompts plus generation must fit max-model-len 24576")


def digest(tokens: list[int]) -> str:
    return hashlib.sha256(json.dumps(tokens, separators=(",", ":")).encode()).hexdigest()


async def read_stream(client, payload, headers, row, output):
    """Track only nonempty token chunks, retaining the last route even on fallback."""
    row["send_ns"] = time.monotonic_ns()
    async with client.stream("POST", "/v1/completions", json=payload, headers=headers) as response:
        if response.status_code != 200:
            message = (await response.aread())[:350].decode(errors="replace")
            raise RuntimeError(f"HTTP {response.status_code}: {message}")
        async for line in response.aiter_lines():
            if not line.startswith("data:"):
                continue
            text = line[5:].strip()
            if text == "[DONE]":
                row["done_ns"] = time.monotonic_ns()
                continue
            event = json.loads(text)
            if event.get("error") is not None:
                raise RuntimeError(f"SSE error: {str(event['error'])[:350]}")
            if event.get("id"):
                row["response_id"] = event["id"]
            if event.get("proxy_metrics"):
                metrics = event["proxy_metrics"]
                row["proxy_metrics"] = metrics
                for key in ("initial_route", "final_route", "admission_fallback"):
                    row[key] = metrics[key]
            if event.get("usage"):
                row["usage"] = event["usage"]
            for choice in event.get("choices", []):
                if choice.get("finish_reason") == "error":
                    raise RuntimeError("Decoder returned finish_reason=error")
                ids = choice.get("token_ids") or []
                if ids:
                    now = time.monotonic_ns()
                    row["chunks"].append([now, len(ids)])
                    row["first_ns"] = row["first_ns"] or now
                    row["last_ns"] = now
                    output.extend(ids)
                    row["n_tokens"] = len(output)
    if row["done_ns"] is None or not row["final_route"]:
        raise RuntimeError("Stream missing [DONE] or PR #19884 proxy_metrics")
    if len(output) != payload["max_tokens"]:
        raise RuntimeError(f"Expected {payload['max_tokens']} output IDs, got {len(output)}. Check return_token_ids.")
    usage = row.get("usage") or {}
    if usage.get("completion_tokens", len(output)) != len(output) or usage.get(
        "prompt_tokens", len(payload["prompt"])
    ) != len(payload["prompt"]):
        raise RuntimeError(f"Token count mismatch in usage: {usage}")
    if row["role"] != "append" or row["arm"] == "A":
        if (row["initial_route"], row["final_route"], row["admission_fallback"]) != ("pd", "pd", False):
            raise RuntimeError("Expected normal P/D routing")
    elif row["initial_route"] != "decoder_local" or (row["final_route"], row["admission_fallback"]) not in (
        ("decoder_local", False),
        ("pd", True),
    ):
        raise RuntimeError("Expected a pinned Decoder-local attempt or its explicit cache-miss fallback")
    row["ttft_ms"] = (row["first_ns"] - row["send_ns"]) / 1e6
    row["tpot_ms"] = (row["done_ns"] - row["first_ns"]) / 1e6 / (len(output) - 1)


async def one_round(client, args, arm, number, seed, handle):
    """Prime sessions, wait for all background streams, then inject full histories."""
    rng = random.Random(seed)
    run_id = f"pcp-{arm}-{number}-{uuid.uuid4().hex[:12]}"
    rows = []

    def tokens(n):
        # Ordinary token IDs shared by Qwen3 variants, below the special token range.
        return [rng.randrange(1000, 30000) for _ in range(n)]

    async def request(role, i, prompt):
        rid = f"{run_id}-{role}-{i:03d}"
        headers = {"X-Request-Id": rid}
        if role != "bg":
            headers["X-Session-ID"] = f"{run_id}-session-{i}"
        payload = dict(
            model=args.served_name,
            prompt=prompt,
            stream=True,
            stream_options={"include_usage": True},
            temperature=0,
            ignore_eos=True,
            return_token_ids=True,
            add_special_tokens=False,
            n=1,
            max_tokens=args.bg_output if role == "bg" else args.turn_output,
        )
        row = dict(
            arm=arm,
            round=number,
            seed=seed,
            role=role,
            index=i,
            request_id=rid,
            session=headers.get("X-Session-ID"),
            ok=False,
            error=None,
            initial_route=None,
            final_route=None,
            admission_fallback=None,
            send_ns=None,
            first_ns=None,
            last_ns=None,
            done_ns=None,
            ttft_ms=None,
            tpot_ms=None,
            n_tokens=0,
            chunks=[],
            prompt_tokens=len(prompt),
            prompt_sha256=digest(prompt),
        )
        rows.append(row)
        output = []
        try:
            await asyncio.wait_for(read_stream(client, payload, headers, row, output), timeout=args.timeout)
            row["ok"] = True
        except asyncio.CancelledError:
            row["error"] = "Cancelled during round cleanup"
            raise
        except Exception as exc:
            row["error"] = f"{type(exc).__name__}: {exc}"[:512]
            raise RuntimeError(f"{rid} {row['error']}") from exc
        finally:
            row["output_sha256"] = digest(output)
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            handle.flush()
        return output

    # The last generated token usually has no KV yet. Keep C computed tokens
    # and one sampled token, then add U-1 new tokens to make C+U exactly.
    prompts = [tokens(args.prefix + 1 - args.turn_output) for _ in range(args.sessions)]
    background = [tokens(256) for _ in range(args.background)]
    additions = [tokens(args.suffix - 1) for _ in prompts]
    jobs = []

    def start(role, inputs):
        tasks = [asyncio.create_task(request(role, i, p)) for i, p in enumerate(inputs)]
        jobs.extend(tasks)
        return tasks

    try:
        outputs = await asyncio.gather(*start("warm", prompts))
        followups = [p + out + addition for p, out, addition in zip(prompts, outputs, additions)]
        bg = start("bg", background)
        deadline = time.monotonic() + args.timeout
        while True:
            await asyncio.sleep(0.005)
            for task in bg:
                if task.done():
                    task.result()
                    raise RuntimeError("Background finished before injection. Increase --bg-output.")
            counts = [r["n_tokens"] for r in rows if r["role"] == "bg"]
            if len(counts) == len(bg) and min(counts) >= 32:
                if max(counts) >= args.bg_output:
                    raise RuntimeError("Background already drained. Increase --bg-output.")
                break
            if time.monotonic() > deadline:
                raise TimeoutError("Not all background streams reached 32 tokens")
        print(f"{arm} round={number} seed={seed} injecting {len(followups)} at bg={counts}", flush=True)
        await asyncio.gather(*bg, *start("append", followups))
    finally:
        for task in jobs:
            if not task.done():
                task.cancel()
        await asyncio.gather(*jobs, return_exceptions=True)
    injected = [r for r in rows if r["role"] == "append"]
    if max(r["send_ns"] for r in injected) >= min(r["last_ns"] for r in rows if r["role"] == "bg"):
        raise RuntimeError("Background did not cover the injection. Increase --bg-output.")
    routes = Counter(r["final_route"] for r in injected)
    print(f"{arm} round={number} append final routes {dict(routes)}", flush=True)
    return routes["decoder_local"]


async def benchmark(args, arm, url, folder, offset=0):
    import httpx

    local_hits = 0
    async with httpx.AsyncClient(base_url=url, timeout=args.timeout, trust_env=False) as client:
        (await client.get("/healthcheck")).raise_for_status()
        with (folder / "requests.jsonl").open("x", encoding="utf-8") as handle:
            await one_round(client, args, arm, 0, args.seed - 1, handle)
            for number in range(offset + 1, offset + args.rounds + 1):
                local_hits += await one_round(client, args, arm, number, args.seed + number, handle)
    if arm != "A" and not local_hits:
        raise RuntimeError("No measured follow-up finished locally. Check prefix caching, KV capacity and fallback.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    workload_args(parser)
    parser.add_argument("--url", default="http://127.0.0.1:19000", help="Proxy base URL, excluding /v1")
    parser.add_argument("--arm", choices=("A", "B", "S"), required=True)
    parser.add_argument("--out", type=Path, required=True, help="New directory for this single arm")
    args = parser.parse_args()
    validate_workload(parser, args)
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out / "workload.json").write_text(json.dumps(vars(args), default=str, indent=2) + "\n")
    asyncio.run(benchmark(args, args.arm, args.url, args.out))
