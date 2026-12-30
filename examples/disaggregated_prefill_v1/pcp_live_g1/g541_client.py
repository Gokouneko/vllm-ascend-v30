# SPDX-License-Identifier: Apache-2.0
"""Drive independent P/D requests and measure SSE intervals aligned to full decode batches."""

import asyncio
import json
from statistics import mean

from g1_verify import digest, require
from g2_audit import _check_ids, _check_route
from g2_metrics import _p95, _stream
from g2_verify import _identity
from g22_plan import cache_salt
from g541_plan import OUTPUT, prompt
from g541_receipt import DISCARD, SAMPLES

GAPS = SAMPLES - 1


def request_id(spec, trial, index):
    salt = cache_salt(spec["nonce"], trial["index"])
    return f"g541-{salt[:20]}-{index:03d}"


async def benchmark(spec, trial, folder):
    """Simultaneously submit a single wave of ordinary requests without any append sessions."""
    import httpx
    from bench import read_stream

    salt = cache_salt(spec["nonce"], trial["index"])
    timeout = spec["timeout"]
    url = f"http://127.0.0.1:{spec['port']}"

    async def send(index):
        ids = prompt(trial["seed"], index)
        row = dict(
            mode=spec["mode"],
            turn="decode",
            role="bg",
            arm="S",
            port=spec["port"],
            index=index,
            cache_salt=salt,
            request_id=request_id(spec, trial, index),
            response_id=None,
            prompt_tokens=len(ids),
            prompt_ids=ids,
            prompt_sha256=digest(ids),
            output_ids=[],
            chunks=[],
            n_tokens=0,
            first_ns=None,
            done_ns=None,
            final_route=None,
            ok=False,
        )
        payload = dict(
            model=spec["served_name"],
            prompt=ids,
            max_tokens=OUTPUT,
            temperature=0,
            n=1,
            ignore_eos=True,
            cache_salt=salt,
            stream=True,
            stream_options={"include_usage": True},
            return_token_ids=True,
            add_special_tokens=False,
        )
        headers = {"X-Request-Id": row["request_id"]}
        try:
            await asyncio.wait_for(read_stream(client, payload, headers, row, row["output_ids"]), timeout)
            require(row["response_id"], "Missing G5.41 response ID")
            _check_route(row, "pd", {})
            row["ok"] = True
        except (asyncio.CancelledError, Exception) as exc:
            row["error"] = f"{type(exc).__name__}: {exc}"[:512]
            raise
        finally:
            row["output_sha256"] = digest(row["output_ids"])
            log.write(json.dumps(row) + "\n")
            log.flush()

    async with httpx.AsyncClient(base_url=url, trust_env=False, timeout=timeout) as client:
        with (folder / "requests.jsonl").open("x") as log:
            jobs = [asyncio.create_task(send(i)) for i in range(trial["load"])]
            try:
                await asyncio.gather(*jobs)
            finally:
                for job in jobs:
                    if not job.done():
                        job.cancel()
                await asyncio.gather(*jobs, return_exceptions=True)


def _window(row, offset, clocks):
    """A multi-token chunk has one arrival clock, so individual token times are unknown."""
    require(
        type(offset) is int and DISCARD < offset < OUTPUT - GAPS and row["send_ns"] <= clocks[0],
        "Invalid G5.41 client window",
    )
    arrivals = [(t, count) for t, count in row["chunks"] for _ in range(count)]
    selected = arrivals[offset : offset + GAPS + 1]
    require(
        all(t >= start for (t, _), start in zip(selected, clocks)),
        "G5.41 output arrived before the corresponding worker step",
    )
    tokens = [t if count == 1 else None for t, count in selected]
    tpot = None if tokens[0] is None or tokens[-1] is None else (tokens[-1] - tokens[0]) / 1e6 / GAPS
    gaps = None if None in tokens else [(b - a) / 1e6 for a, b in zip(tokens, tokens[1:])]
    return tpot, gaps


def evidence(spec, trial, folder, receipt):
    """Match each original response to the worker and use only the common steady-state steps."""
    rows = [json.loads(line) for line in (folder / "requests.jsonl").read_text().splitlines()]
    load = trial["load"]
    ids, offsets, clocks = (receipt[key] for key in ("ids", "offsets", "times_ns"))
    require(
        len(rows) == len(ids) == len(set(ids)) == len(offsets) == load > 0
        and len(clocks) == GAPS + 1
        and all(type(r["index"]) is int for r in rows)
        and {r["index"] for r in rows} == set(range(load)),
        "Incomplete G5.41 stream or worker evidence",
    )
    rows.sort(key=lambda r: r["index"])
    salt = cache_salt(spec["nonce"], trial["index"])
    responses, owners = set(), {}
    first, tpots, intervals = [], [], []
    merged = 0
    for i, row in enumerate(rows):
        response = row["response_id"]
        require(
            row["mode"] == spec["mode"]
            and row["port"] == spec["port"]
            and (row["turn"], row["role"], row["arm"]) == ("decode", "bg", "S")
            and row["cache_salt"] == salt
            and row["request_id"] == request_id(spec, trial, i)
            and isinstance(response, str)
            and response.strip()
            and response not in responses
            and _identity(ids[i], row),
            f"Wrong G5.41 request binding at stream {i}",
        )
        responses.add(response)
        _check_route(row, "pd", owners)
        owner = row["proxy_metrics"].get("decoder_owner")
        if isinstance(owner, str) and ":" in owner:
            require(owner.rsplit(":", 1)[1] == str(spec["port"] + 2), "Wrong G5.41 decoder port")
        _check_ids(row, prompt(trial["seed"], i), OUTPUT)
        metrics, _ = _stream(row)
        first.append(metrics["ttft_ms"])
        tpot, gaps = _window(row, offsets[i], clocks)
        tpots.append(tpot)
        if gaps is None:
            merged += 1
        else:
            intervals.extend(gaps)
    return dict(
        client_tpot_ms=mean(tpots) if None not in tpots else None,
        client_p95_ms=None if merged else _p95(intervals),
        prompt_hashes=[r["prompt_sha256"] for r in rows],
        output_hashes=[r["output_sha256"] for r in rows],
        merged_streams=merged,
        ttft_ms=mean(first),
    )
