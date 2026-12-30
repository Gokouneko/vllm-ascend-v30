# SPDX-License-Identifier: Apache-2.0
"""Load each assistant through its own pinned P/D proxy and reconstruct its decode timings."""

import asyncio
import json
import random
from types import SimpleNamespace

from g1_verify import digest, require
from g2_audit import _check_ids, _check_route
from g2_metrics import _background
from g22_plan import cache_salt

HELPER_READY = 4
HELPER_OUTPUT = 128
LOG = "helper-requests.jsonl"


def helper_prompt(seed, device, index):
    """The same stream gets the same prompt across both arms and all workload levels."""
    rng = random.Random(f"g540-helper-{seed}-{device}-{index}")
    return [rng.randrange(1000, 30000) for _ in range(256)]


def _request_id(salt, device, index):
    return f"g540-{salt[:20]}-d{device}-{index:03d}"


async def start_helpers(a, folder, salt, stack, jobs):
    """Use the owner's task list and cleanup stack so both sets of streams fail together."""
    import httpx
    from bench import read_stream

    require(isinstance(salt, str) and salt and len(a.g540_helpers) == 3, "Missing G5.40 salt or helpers")
    log = stack.enter_context((folder / LOG).open("x"))
    clients = {
        device: await stack.enter_async_context(
            httpx.AsyncClient(base_url=f"http://127.0.0.1:{port}", trust_env=False, timeout=a.timeout)
        )
        for device, port in a.g540_helpers.items()
    }
    rows = []

    async def send(row):
        payload = dict(
            model=a.served_name,
            prompt=row["prompt_ids"],
            cache_salt=salt,
            temperature=0,
            ignore_eos=True,
            n=1,
            return_token_ids=True,
            add_special_tokens=False,
            stream=True,
            stream_options={"include_usage": True},
            max_tokens=HELPER_OUTPUT,
        )
        headers = {"X-Request-Id": row["request_id"]}
        try:
            await asyncio.wait_for(
                read_stream(clients[row["device"]], payload, headers, row, row["output_ids"]), a.timeout
            )
            require(row["response_id"], "Missing G5.40 helper response ID")
            _check_route(row, "pd", {})
            row["ok"] = True
        except (asyncio.CancelledError, Exception) as exc:
            row["error"] = f"{type(exc).__name__}: {exc}"[:512]
            raise
        finally:
            row["output_sha256"] = digest(row["output_ids"])
            log.write(json.dumps(row) + "\n")
            log.flush()

    for device, port in a.g540_helpers.items():
        for index in range(a.helper_load):
            prompt = helper_prompt(a.seed, device, index)
            row = dict(
                device=device,
                port=port,
                index=index,
                cache_salt=salt,
                request_id=_request_id(salt, device, index),
                response_id=None,
                turn="helper",
                role="bg",
                arm="S",
                prompt_ids=prompt,
                prompt_tokens=len(prompt),
                prompt_sha256=digest(prompt),
                output_ids=[],
                n_tokens=0,
                chunks=[],
                ok=False,
                first_ns=None,
                done_ns=None,
                final_route=None,
            )
            rows.append(row)
            jobs.append(asyncio.create_task(send(row)))
    return rows


def evidence(folder, spec, trial, append):
    """Rebuild assistant identities and latencies from the raw streams, in stable device/index order."""
    from launch_g5 import proxy_port

    path = folder / LOG
    load = trial["helper_load"]
    if not load:
        require(not path.exists(), "Unexpected G5.40 traffic on idle assistants")
        return []
    endpoints = SimpleNamespace(devices=spec["devices"], port=spec["port"])
    ports = {d: proxy_port(endpoints, d) for d in spec["devices"] if d != trial["owner"]}
    require(len(ports) == 3 and path.is_file(), "Missing G5.40 helper traffic")
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    expected = {(d, i) for d in ports for i in range(load)}
    require(
        len(rows) == len(expected)
        and all(type(r["device"]) is int and type(r["index"]) is int for r in rows)
        and {(r["device"], r["index"]) for r in rows} == expected,
        "Missing or duplicate helper stream",
    )
    salt = cache_salt(spec["nonce"], trial["index"])
    responses, owners, result = set(), {}, []
    for row in sorted(rows, key=lambda r: (r["device"], r["index"])):
        d, i, response = row["device"], row["index"], row["response_id"]
        require(
            row["port"] == ports[d]
            and row["cache_salt"] == salt
            and row["request_id"] == _request_id(salt, d, i)
            and (row["turn"], row["role"], row["arm"]) == ("helper", "bg", "S")
            and isinstance(response, str)
            and response.strip()
            and response not in responses,
            f"Unexpected D{d} helper endpoint or request",
        )
        responses.add(response)
        _check_route(row, "pd", owners.setdefault(d, {}))
        # Some older PR backports omit decoder_owner or use a symbolic name.
        # Current server_key normalizes the loopback host to 0.0.0.0.
        owner = row["proxy_metrics"].get("decoder_owner")
        if isinstance(owner, str) and ":" in owner:
            decoder_port = spec["port"] + 2 + 2 * spec["devices"].index(d)
            require(owner.rsplit(":", 1)[1] == str(decoder_port), f"Wrong D{d} decoder port")
        _check_ids(row, helper_prompt(trial["seed"], d, i), HELPER_OUTPUT)
        metrics = _background(row, append["send_ns"], append["first_ns"])
        require(
            metrics["covers_append"] and metrics["tokens_before_send"] >= HELPER_READY,
            f"D{d} helper {i} did not span the append",
        )
        result.append(
            dict(
                device=d,
                index=i,
                request_id=row["request_id"],
                response_id=response,
                prompt_sha256=row["prompt_sha256"],
                output_sha256=row["output_sha256"],
                tpot_ms=metrics["tpot_ms"],
                max_gap_ms=metrics["append_max_gap_ms"],
                first_ns=row["first_ns"],
                last_ns=row["last_ns"],
                before=metrics["tokens_before_send"],
            )
        )
    return result
