# SPDX-License-Identifier: Apache-2.0
"""Inject one pinned G1 append while the same decoder serves active background streams."""

from __future__ import annotations

import asyncio
import json
import random
import uuid
from contextlib import AsyncExitStack

from launch_g1 import OUTPUT

READY = 32
SUFFIXES = (1024, 2048, 3072, 4096, 6144)
STREAM_EXPERIMENTS = ("G4C", "G4D", "G4E", "G4F", "G4G", "G4H", "G4I", "G4J")


def valid_background(config):
    count = config["background"]
    if config.get("experiment") == "G5" and config.get("g540_load") and config.get("owner_loads") is not None:
        from g5_sweeps import G540_OWNER_LOADS

        return type(count) is int and count in G540_OWNER_LOADS and count in config["owner_loads"]
    return type(count) is int and 1 <= count <= 16


def ready_tokens(experiment):
    """Set the minimum number of received tokens, independent of the actual runner position."""
    if experiment == "G4I":
        import g4i_plan

        return g4i_plan.READY
    return READY


def validate_suffix(suffix, experiment=None):
    if experiment == "G5":
        if type(suffix) is not int or not 128 <= suffix <= 8192 or suffix % 128:
            raise ValueError("G5 expects 128..8192 new tokens in complete 128-token blocks")
        return
    if type(suffix) is not int or suffix not in SUFFIXES:
        raise ValueError(f"Expected append suffix in {SUFFIXES}, got {suffix!r}")


def input_rngs(seed, stream, experiment=None):
    """Keep the resident prime identical while varying append/reuse and background inputs."""
    if experiment == "G4I":
        import g4i_plan

        if seed != g4i_plan.SEED or stream != g4i_plan.STREAM:
            raise ValueError("G4I requires the original G4H seed and input 2")
        experiment = "G4H"
    prime = random.Random(seed)
    if stream is None and experiment not in STREAM_EXPERIMENTS:
        # Earlier experiments draw prime, append and reuse from one continuous generator.
        target = prime
        background = random.Random(f"g2-bg-{seed}")
    else:
        namespace = "g4h" if experiment in ("G4H", "G4J") else "g4c"
        if type(stream) is not int or stream not in (1, 2) or experiment not in (None, *STREAM_EXPERIMENTS):
            raise ValueError(f"Expected {namespace.upper()} input stream 1 or 2")
        target = random.Random(f"{namespace}-append-{seed}-{stream}")
        background = random.Random(f"{namespace}-bg-{seed}-{stream}")
    return dict(prime=prime, append=target, reuse=target, bg=background)


def _check_overlap(bg, append, ready=READY):
    for row in bg:
        before = sum(n for timestamp, n in row["chunks"] if timestamp < append["send_ns"])
        if before < ready or row["last_ns"] <= append["first_ns"]:
            raise RuntimeError(f"{row['request_id']} did not cover append TTFT. Increase --bg-output.")


async def turns(a, mode, folder, client, *, cache_salt=None, suffix=4096):
    """Keep the target input independent of background concurrency and request order."""
    from bench import digest, read_stream

    experiment = getattr(a, "experiment", None)
    validate_suffix(suffix, experiment)
    append_length = 8192 + suffix
    ready = ready_tokens(experiment)
    if not valid_background(vars(a)) or not ready < a.bg_output <= 24576 - 256:
        raise ValueError(f"Invalid planned background load or output length (expected {ready + 1}..24320 tokens)")
    if cache_salt is not None and (not isinstance(cache_salt, str) or not cache_salt.strip()):
        raise ValueError("Expected a nonempty cache salt")
    stream = getattr(a, "g4c_stream", None)
    rngs = input_rngs(a.seed, stream, experiment)
    task = None
    if (
        getattr(a, "g59", False)
        or getattr(a, "g510", False)
        or getattr(a, "g511", False)
        or getattr(a, "g512", False)
        or getattr(a, "g513", False)
        or getattr(a, "g514", False)
        or getattr(a, "g515", False)
        or getattr(a, "g516", False)
        or getattr(a, "g517", False)
        or getattr(a, "g518", False)
        or getattr(a, "g520", False)
        or getattr(a, "g521", False)
        or getattr(a, "g523", False)
        or getattr(a, "g524", False)
        or getattr(a, "g525", False)
        or getattr(a, "g526", False)
        or getattr(a, "g527", False)
    ):
        from g59_inputs import for_run, reuse_reply

        task = for_run(vars(a), a.seed, suffix)
    bg_rng = rngs["bg"]
    session = f"g2-{mode}-{uuid.uuid4().hex}"
    rows = []
    owners = {}

    def make_row(turn, number, prompt, index=0):
        is_bg = turn == "bg"
        row = dict(
            mode=mode,
            arm="S",
            round=number,
            seed=a.seed,
            turn=turn,
            role="bg" if is_bg else "warm" if turn == "prime" else "append",
            index=index,
            session=None if is_bg else session,
            request_id=f"{session}-bg-{index:03d}" if is_bg else f"{session}-{turn}",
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
            send_ns=None,
            first_ns=None,
            last_ns=None,
            done_ns=None,
        )
        if stream is not None:
            row["g4c_stream"] = stream
        rows.append(row)
        return row

    async def send(row):
        headers = {"X-Request-Id": row["request_id"]}
        if row["session"]:
            headers["X-Session-ID"] = row["session"]
        payload = dict(
            model=a.served_name,
            prompt=row["prompt_ids"],
            temperature=0,
            ignore_eos=True,
            n=1,
            return_token_ids=True,
            add_special_tokens=False,
            stream=True,
            stream_options={"include_usage": True},
            max_tokens=a.bg_output if row["role"] == "bg" else OUTPUT,
        )
        if cache_salt is not None:
            payload["cache_salt"] = row["cache_salt"] = cache_salt
        try:
            await asyncio.wait_for(read_stream(client, payload, headers, row, row["output_ids"]), timeout=a.timeout)
            if not row["response_id"] or row["admission_fallback"]:
                raise RuntimeError("Missing response ID or decoder-local admission fallback")
            metrics = row.get("proxy_metrics") or {}
            if metrics.get("recovered") or metrics.get("recovery_count"):
                raise RuntimeError("Request was retried on a different route")
            # Old backports can omit these fields. The launch plan uses one single-rank D.
            for field in ("decoder_owner", "decoder_dp_rank", "decoder_engine_epoch"):
                value = metrics.get(field)
                if value is not None and value != owners.setdefault(field, value):
                    raise RuntimeError(f"Decoder changed across streams: {field}")
            row["ok"] = True
        except asyncio.CancelledError:
            row["error"] = "Cancelled after another request failed"
            raise
        except Exception as exc:
            row["error"] = f"{type(exc).__name__}: {exc}"[:512]
            raise RuntimeError(f"{row['request_id']} {row['error']}") from exc
        finally:
            row["output_sha256"] = digest(row["output_ids"])
            log.write(json.dumps(row) + "\n")
            log.flush()

    def target(turn, number, size, history):
        if task is not None:
            prompt = history + task[turn]
            if len(prompt) != size:
                raise ValueError(f"Invalid G5.9 {turn} token count")
            return make_row(turn, number, prompt)
        rng = rngs[turn]
        prompt = history + [rng.randrange(1000, 30000) for _ in range(size - len(history))]
        return make_row(turn, number, prompt)

    async with AsyncExitStack() as stack:
        log = stack.enter_context((folder / "requests.jsonl").open("x"))
        prime = target("prime", 1, 8161, [])
        await send(prime)
        bg = [make_row("bg", 2, [bg_rng.randrange(1000, 30000) for _ in range(256)], i) for i in range(a.background)]
        jobs, helpers = [], []
        try:
            if getattr(a, "helper_load", 0):
                from g540_client import HELPER_READY, start_helpers

                # A loaded PCP worker returns to local decode after its early KV transfer.
                # Drain its short wake before timing either side of the comparison.
                await asyncio.gather(*getattr(a, "helper_wakes", ()))
                helpers = await start_helpers(a, folder, cache_salt, stack, jobs)
            jobs.extend(asyncio.create_task(send(row)) for row in bg)
            # read_stream publishes token counts as each SSE chunk arrives. Every task has a deadline.
            while True:
                await asyncio.sleep(0.005)
                for job in jobs:
                    if job.done():
                        job.result()
                        raise RuntimeError("Background finished before injection. Increase --bg-output.")
                counts = [r["n_tokens"] for r in bg]
                if max(counts) >= a.bg_output:
                    raise RuntimeError("Background drained before injection. Increase --bg-output.")
                if helpers and min(r["n_tokens"] for r in helpers) < HELPER_READY:
                    continue
                if min(counts) >= ready:
                    break

            append = target("append", 2, append_length, prime["prompt_ids"] + prime["output_ids"])
            record = dict(
                mode=mode,
                port=a.link_port,
                model=str(a.model),
                prompt_sha256=append["prompt_sha256"],
                background=a.background,
                background_requests=[dict(request_id=r["request_id"], response_id=r["response_id"]) for r in bg],
            )
            if suffix != 4096:
                record["suffix"] = suffix
            if stream is not None:
                record["g4c_stream"] = stream
            temp = folder / "armed.tmp"
            temp.write_text(json.dumps(record))
            temp.replace(folder / "armed.json")
            print(f"{mode}: sending {suffix}-token append at background token counts {counts}", flush=True)
            jobs.append(asyncio.create_task(send(append)))
            await asyncio.gather(*jobs)
            _check_overlap(bg, append, ready)
            if helpers:
                _check_overlap(helpers, append, HELPER_READY)
        finally:
            for job in jobs:
                if not job.done():
                    job.cancel()
            await asyncio.gather(*jobs, return_exceptions=True)

        reply = append["output_ids"]
        if task is not None and "reuse_bridge" in task:
            reply = reuse_reply(a.model, task, reply)
        reuse = target("reuse", 3, append_length + 128, append["prompt_ids"] + reply)
        await send(reuse)
    return rows


async def benchmark(a, mode, folder, *, cache_salt=None, suffix=4096):
    import httpx

    async with httpx.AsyncClient(base_url=f"http://127.0.0.1:{a.port}", trust_env=False, timeout=a.timeout) as client:
        return await turns(a, mode, folder, client, cache_salt=cache_salt, suffix=suffix)
