# SPDX-License-Identifier: Apache-2.0
"""Reconstruct each branch of a pinned G5.37 session and check the actual client schedule."""

import json
import re

import g59_inputs
import g537_client
from g1_verify import require
from g2_audit import _check_ids, _check_route
from g2_metrics import _stream
from g22_plan import cache_salt
from g537_plan import APPEND_OUTPUT, BG_INPUT, BG_OUTPUT, milestones
from launch_g1 import OUTPUT


def _ordered(rows, turn, count):
    group = sorted((r for r in rows if r["turn"] == turn), key=lambda r: r["index"])
    require([r["index"] for r in group] == list(range(count)), f"Missing or duplicate G5.37 {turn}")
    return group


def _check_schedule(prime, bg, appends, reuse, targets):
    require(
        all(prime["done_ns"] <= r["send_ns"] and r["done_ns"] <= reuse["send_ns"] for r in bg)
        and appends[-1]["done_ns"] <= reuse["send_ns"],
        "Prime or reuse overlaps G5.37 trial",
    )
    for i, request in enumerate(appends):
        send = request["send_ns"]
        before = [sum(n for t, n in r["chunks"] if t < send) for r in bg]
        require(
            (i == 0 or appends[i - 1]["done_ns"] <= send)
            and min(before) >= targets[i]
            and (i + 1 == len(targets) or max(before) < targets[i + 1])
            and send < request["first_ns"] < min(r["last_ns"] for r in bg),
            f"G5.37 append {i} missed its injection window or overlapped another request",
        )


def validate(folder, spec, trial):
    """Return verified raw rows and quality evidence. Never include raw prompts in the summary."""
    require(not (folder / "skipped.json").exists() and not any(folder.glob("failed-*.json")), "Aborted G5.37 trial")
    k, count, mode, seed = (trial[key] for key in ("injections", "background", "mode", "seed"))
    targets = milestones(k)
    require(mode in ("B1", "C") and count in (4, 16) and trial["suffix"] == 4096, "Invalid G5.37 trial")
    rows = [json.loads(line) for line in (folder / "requests.jsonl").read_text().splitlines() if line.strip()]
    require(
        len(rows) == count + k + 2 and all(isinstance(r, dict) and type(r.get("index")) is int for r in rows),
        "Unexpected G5.37 request count or index",
    )
    for key in ("request_id", "response_id"):
        values = [r.get(key) for r in rows]
        require(
            all(isinstance(value, str) and value.strip() for value in values) and len(set(values)) == len(rows),
            f"Missing or repeated G5.37 {key}",
        )
    prime, reuse = (_ordered(rows, name, 1)[0] for name in ("prime", "reuse"))
    bg, appends = _ordered(rows, "bg", count), _ordered(rows, "append", k)
    session = prime["session"]
    require(isinstance(session, str) and re.fullmatch(f"g537-{mode}-[0-9a-f]{{32}}", session), "Invalid G5.37 session")
    salt = cache_salt(spec["nonce"], trial["index"])
    owners = {}
    for row in rows:
        turn, index = row["turn"], row["index"]
        role = "bg" if turn == "bg" else "warm" if turn == "prime" else "append"
        number = 1 if turn == "prime" else 3 if turn == "reuse" else 2
        suffix = f"-{index:03d}" if turn in ("bg", "append") else ""
        require(
            (row["mode"], row["arm"], row["role"], row["round"], row["seed"]) == (mode, "S", role, number, seed)
            and row["session"] == (None if role == "bg" else session)
            and row["request_id"] == f"{session}-{turn}{suffix}"
            and row["cache_salt"] == salt
            and not row.get("error"),
            f"G5.37 {turn} identity or session mismatch",
        )
        _check_route(row, "decoder_local" if role == "append" else "pd", owners)
        _stream(row)

    _check_schedule(prime, bg, appends, reuse, targets)
    prime_ids, tasks = g537_client.prompts(spec, seed, k)
    require(len(prime_ids) == 8161 and len(tasks) == k, "Unexpected G5.37 prime or task count")
    _check_ids(prime, prime_ids, OUTPUT)
    backgrounds = g537_client.background_prompts(seed, count)
    require(len(backgrounds) == count, "Unexpected G5.37 background count")
    for row, ids in zip(bg, backgrounds):
        require(len(ids) == BG_INPUT, "Unexpected G5.37 background input length")
        _check_ids(row, ids, BG_OUTPUT)

    # Every injection branches from the same prime. An earlier branch must never
    # be included in the history of another injection or in the final reuse.
    history = prime_ids + prime["output_ids"]
    expected = dict(
        mode=mode,
        port=trial["port"],
        model=str(spec["model"]),
        background=count,
        background_requests=[dict(request_id=r["request_id"], response_id=r["response_id"]) for r in bg],
    )
    for i, (row, task) in enumerate(zip(appends, tasks)):
        prompt = history + task["append"]
        require(len(prompt) == 12288, "Unexpected G5.37 append input length")
        _check_ids(row, prompt, APPEND_OUTPUT)
        armed = json.loads((folder / f"event-{i:02d}" / "armed.json").read_bytes())
        require(armed == dict(expected, prompt_sha256=row["prompt_sha256"]), f"Wrong G5.37 armed event {i}")
    last = appends[-1]
    prompt = last["prompt_ids"] + last["output_ids"] + tasks[-1]["reuse"]
    require(len(prompt) == 12416, "Unexpected G5.37 reuse input length")
    _check_ids(reuse, prompt, OUTPUT)

    model, answer = spec["model"], tasks[-1]["answers"]["reuse"]
    quality = dict(
        append_inputs=[r["prompt_sha256"] for r in appends],
        append_outputs=[r["output_sha256"] for r in appends],
        append_correct=[
            g59_inputs.score(model, r["output_ids"], task["answers"]["append"]) for r, task in zip(appends, tasks)
        ],
        background_inputs=[r["prompt_sha256"] for r in bg],
        background_outputs=[r["output_sha256"] for r in bg],
        reuse_input=reuse["prompt_sha256"],
        reuse_output=reuse["output_sha256"],
        reuse_correct=g59_inputs.score(model, reuse["output_ids"], answer),
        reuse_leaked=g59_inputs.contains_answer(model, last["output_ids"], answer),
    )
    return prime, bg, appends, reuse, quality
