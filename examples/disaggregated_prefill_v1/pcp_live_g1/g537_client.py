# SPDX-License-Identifier: Apache-2.0
"""Send independent continuations of one primed prefix during a single background decode."""

import asyncio
import json
import uuid

import g59_inputs
from g1_verify import digest, require
from g2_audit import _check_route
from g2_client import _check_overlap, input_rngs
from g2_metrics import _stream
from g5_plan import save
from g537_plan import APPEND_OUTPUT, BG_INPUT, BG_OUTPUT, milestones
from launch_g1 import OUTPUT


def prompts(spec, seed, injections):
    """Build every question before timing. Only the first task primes the session."""
    slots = milestones(injections)
    separator = g59_inputs._tokenizer(spec["model"]).encode("-", add_special_tokens=False).ids
    require(len(separator) == 1, "Unexpected G5.37 separator")
    tasks = []
    for i in range(len(slots)):
        task = g59_inputs.for_run(spec, seed + i, 4096)
        # Keep the retrieval question at the end and schedule exactly 128 new tokens on reuse.
        reuse = separator * (OUTPUT - APPEND_OUTPUT) + task["reuse"]
        require(
            len(task["prime"]) == 8161 and len(task["append"]) == 4095 and len(reuse) + APPEND_OUTPUT == 128,
            "Unexpected G5.37 task lengths",
        )
        tasks.append(dict(task, reuse=reuse))
    # The final sampled prime token occupies the first position of the next KV block.
    first_blocks = {tuple(task["append"][:127]) for task in tasks}
    require(len(first_blocks) == injections, "G5.37 branches must not share a cached append block")
    return tasks[0]["prime"], tasks


def background_prompts(seed, count):
    rng = input_rngs(seed, None, "G5")["bg"]
    return [[rng.randrange(1000, 30000) for _ in range(BG_INPUT)] for _ in range(count)]


async def turns(a, mode, folder, client, *, cache_salt, suffix=4096):
    from bench import read_stream

    require(suffix == 4096 and mode in ("B1", "C"), "Unexpected G5.37 mode or suffix")
    require(a.background in (4, 16) and a.bg_output == BG_OUTPUT, "Unexpected G5.37 decode load")
    require(isinstance(cache_salt, str) and cache_salt.strip(), "G5.37 requires a fresh cache salt")
    slots = milestones(a.injections)
    prefix, tasks = prompts(vars(a), a.seed, a.injections)
    session = f"g537-{mode}-{uuid.uuid4().hex}"
    rows, owners = [], {}

    def row(turn, prompt, index=0):
        name = f"{turn}-{index:03d}" if turn in ("bg", "append") else turn
        record = dict(
            mode=mode,
            arm="S",
            round={"prime": 1, "reuse": 3}.get(turn, 2),
            seed=a.seed,
            turn=turn,
            role={"prime": "warm", "bg": "bg"}.get(turn, "append"),
            index=index,
            session=None if turn == "bg" else session,
            request_id=f"{session}-{name}",
            response_id=None,
            cache_salt=cache_salt,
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
        rows.append(record)
        return record

    async def send(record):
        headers = {"X-Request-Id": record["request_id"]}
        if record["session"]:
            headers["X-Session-ID"] = record["session"]
        budget = {"bg": BG_OUTPUT, "append": APPEND_OUTPUT}.get(record["turn"], OUTPUT)
        payload = dict(
            model=a.served_name,
            prompt=record["prompt_ids"],
            temperature=0,
            ignore_eos=True,
            n=1,
            return_token_ids=True,
            add_special_tokens=False,
            cache_salt=cache_salt,
            stream=True,
            stream_options={"include_usage": True},
            max_tokens=budget,
        )
        try:
            await asyncio.wait_for(read_stream(client, payload, headers, record, record["output_ids"]), a.timeout)
            require(record["response_id"] and len(record["output_ids"]) == budget, "Incomplete G5.37 stream")
            _check_route(record, "decoder_local" if record["role"] == "append" else "pd", owners)
            record["ok"] = True
        except (asyncio.CancelledError, Exception) as exc:
            record["error"] = type(exc).__name__
            raise

    async def inject():
        for i, ready in enumerate(slots):
            limit = slots[i + 1] if i + 1 < len(slots) else BG_OUTPUT
            while True:
                counts = [r["n_tokens"] for r in bg]
                require(max(counts) < limit, f"G5.37 event {i} missed its injection window")
                if min(counts) >= ready:
                    break
                await asyncio.sleep(0.001)
            require(all(r["response_id"] for r in bg), "Missing background IDs")
            save(
                folder / f"event-{i:02d}" / "armed.json",
                dict(
                    mode=mode,
                    port=a.link_port,
                    model=str(a.model),
                    prompt_sha256=appends[i]["prompt_sha256"],
                    background=a.background,
                    background_requests=[dict(request_id=r["request_id"], response_id=r["response_id"]) for r in bg],
                ),
            )
            # One proxy session can only have one outstanding continuation.
            await send(appends[i])

    with (folder / "requests.jsonl").open("x") as log:
        try:
            prime = row("prime", prefix)
            await send(prime)
            history = prefix + prime["output_ids"]
            bg = [row("bg", ids, i) for i, ids in enumerate(background_prompts(a.seed, a.background))]
            appends = [row("append", history + task["append"], i) for i, task in enumerate(tasks)]
            jobs = [asyncio.create_task(send(r)) for r in bg]
            jobs.append(asyncio.create_task(inject()))
            try:
                await asyncio.gather(*jobs)
            finally:
                for job in jobs:
                    if not job.done():
                        job.cancel()
                await asyncio.gather(*jobs, return_exceptions=True)

            for i, (append, ready) in enumerate(zip(appends, slots)):
                _check_overlap(bg, append, ready)
                if i + 1 < len(slots):
                    limit = slots[i + 1]
                    for r in bg:
                        before = sum(n for t, n in r["chunks"] if t < append["send_ns"])
                        require(before < limit, f"G5.37 event {i} sent after the next trigger")
            last = appends[-1]
            await send(row("reuse", last["prompt_ids"] + last["output_ids"] + tasks[-1]["reuse"]))
            require(len({r["response_id"] for r in rows}) == len(rows), "Duplicate G5.37 response ID")
            for record in rows:
                _stream(record)
        finally:
            # Keep serialization of 8 * 12k prompt IDs outside the measured token intervals.
            for record in rows:
                if record["send_ns"] is not None or "error" in record:
                    record["output_sha256"] = digest(record["output_ids"])
                    log.write(json.dumps(record, separators=(",", ":")) + "\n")
    return rows


async def benchmark(a, mode, folder, *, cache_salt, suffix=4096):
    import httpx

    async with httpx.AsyncClient(base_url=f"http://127.0.0.1:{a.port}", trust_env=False, timeout=a.timeout) as client:
        return await turns(a, mode, folder, client, cache_salt=cache_salt, suffix=suffix)
