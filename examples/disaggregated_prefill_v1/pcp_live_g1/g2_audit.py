# SPDX-License-Identifier: Apache-2.0
"""Audit G2 client data without importing vLLM, torch, or any accelerator runtime."""

from __future__ import annotations

from itertools import zip_longest

from g1_verify import TURNS, digest, require
from g2_client import input_rngs, ready_tokens, valid_background, validate_suffix
from g2_metrics import _stream
from launch_g1 import OUTPUT


def _check_route(row, expected, owners):
    proxy = row["proxy_metrics"]
    for source in (row, proxy):
        require(
            source["initial_route"] == source["final_route"] == expected and source["admission_fallback"] is False,
            f"{row['turn']} routing or fallback mismatch",
        )
    require(not proxy.get("recovered") and not proxy.get("recovery_count"), "Decoder recovery")
    # Older proxies omit these keys. Check every value they did record.
    for field in ("decoder_owner", "decoder_dp_rank", "decoder_engine_epoch"):
        value = proxy.get(field)
        if value is not None:
            require(owners.setdefault(field, value) == value, f"Mixed {field} values")


def _check_ids(row, expected_prompt, n):
    prompt, output = row["prompt_ids"], row["output_ids"]
    name = row["turn"]
    require(
        isinstance(prompt, list)
        and isinstance(output, list)
        and len(prompt) == row["prompt_tokens"] == len(expected_prompt)
        and len(output) == row["n_tokens"] == n
        and all(type(token) is int and token >= 0 for token in prompt + output),
        f"{name} invalid token IDs or lengths",
    )
    require(prompt == expected_prompt, f"{name} prompt does not match the seed or previous turns")
    require(
        digest(prompt) == row["prompt_sha256"] and digest(output) == row["output_sha256"], f"{name} digest mismatch"
    )
    usage = row.get("usage") or {}
    require(
        usage.get("completion_tokens", n) == n and usage.get("prompt_tokens", len(prompt)) == len(prompt),
        f"{name} usage mismatch",
    )


def validate_rows(rows, config, mode, *, suffix=4096):
    """Rebuild the pinned history and both seeded input streams irrespective of log order."""
    validate_suffix(suffix, config.get("experiment"))
    append_length = 8192 + suffix
    seed, count, n = config["seed"], config["background"], config["bg_output"]
    ready = ready_tokens(config.get("experiment"))
    require(
        mode in ("B1", "C", "AUTO") and valid_background(config) and ready < n <= 24576 - 256,
        "Invalid G2 configuration",
    )
    require(len(rows) == count + len(TURNS), "Unexpected G2 request count")
    for key in ("request_id", "response_id"):
        ids = [r[key] for r in rows]
        require(
            all(isinstance(s, str) and s.strip() for s in ids) and len(set(ids)) == len(rows),
            f"Missing or duplicate {key}",
        )
    target = {r["turn"]: r for r in rows if r["turn"] in TURNS}
    bg = sorted((r for r in rows if r["turn"] == "bg"), key=lambda r: r["index"])
    require(target.keys() == set(TURNS) and [r["index"] for r in bg] == list(range(count)), "Missing or duplicate turn")
    session = target["prime"]["session"]
    require(isinstance(session, str) and session.startswith(f"g2-{mode}-"), "Invalid pinned G2 session")
    owners = {}
    stream = config.get("g4c_stream")
    rngs = input_rngs(seed, stream, config.get("experiment"))
    if stream is None:
        require(all("g4c_stream" not in row for row in rows), "Unexpected G4C input stream")
    else:
        require(
            all(type(row.get("g4c_stream")) is int and row["g4c_stream"] == stream for row in rows),
            "Missing or mismatched G4C input stream",
        )
    task = None
    if (
        config.get("g59")
        or config.get("g510")
        or config.get("g511")
        or config.get("g512")
        or config.get("g513")
        or config.get("g514")
        or config.get("g515")
        or config.get("g516")
        or config.get("g517")
        or config.get("g518")
        or config.get("g520")
        or config.get("g521")
        or config.get("g523")
        or config.get("g524")
        or config.get("g525")
        or config.get("g526")
        or config.get("g527")
    ):
        from g59_inputs import for_run, reuse_reply

        task = for_run(config, seed, suffix)
    history = []
    for turn, number, size in (
        ("prime", 1, 8161),
        ("append", 2, append_length),
        ("reuse", 3, append_length + 128),
        ("bg", 2, 256),
    ):
        is_bg = turn == "bg"
        role = "bg" if is_bg else "warm" if turn == "prime" else "append"
        for i, row in enumerate(bg if is_bg else [target[turn]]):
            rid = f"{session}-bg-{i:03d}" if is_bg else f"{session}-{turn}"
            require(
                (row["mode"], row["arm"], row["seed"], row["role"], row["round"]) == (mode, "S", seed, role, number)
                and type(row["index"]) is int
                and row["index"] == i
                and row["request_id"] == rid
                and row["session"] == (None if is_bg else session)
                and not row.get("error"),
                f"{turn} identity or session mismatch",
            )
            _check_route(row, "decoder_local" if role == "append" else "pd", owners)
            _stream(row)
            prefix = [] if is_bg else history
            if task is not None and not is_bg:
                prompt = prefix + task[turn]
                require(len(prompt) == size, f"Invalid G5.9 {turn} token count")
            else:
                source = rngs[turn]
                prompt = prefix + [source.randrange(1000, 30000) for _ in range(size - len(prefix))]
            _check_ids(row, prompt, n if is_bg else OUTPUT)
            if turn == "append" and task is not None and "reuse_bridge" in task:
                history = prompt + reuse_reply(config["model"], task, row["output_ids"])
            elif not is_bg:
                history = prompt + row["output_ids"]

    append = target["append"]
    require(
        append["send_ns"] < append["first_ns"] and append["done_ns"] <= target["reuse"]["send_ns"],
        "Invalid append or reuse timing",
    )
    for row in bg:
        before = sum(k for t, k in row["chunks"] if t < append["send_ns"])
        require(
            target["prime"]["done_ns"] <= row["send_ns"]
            and row["done_ns"] <= target["reuse"]["send_ns"]
            and before >= ready
            and row["last_ns"] > append["first_ns"],
            f"Background {row['index']} did not span the append or overlapped prime/reuse",
        )
    return dict(**target, bg=bg)


def compare_rows(b1, c):
    """Report the first differing token per field and request, including downstream history changes."""
    require(len(b1["bg"]) == len(c["bg"]), "Unpaired G2 backgrounds")
    mismatches = []
    for turn in (*TURNS, "bg"):
        left, right = (arm[turn] if turn == "bg" else [arm[turn]] for arm in (b1, c))
        for index, (a, b) in enumerate(zip(left, right)):
            for field in ("prompt_ids", "output_ids"):
                for position, (x, y) in enumerate(zip_longest(a[field], b[field])):
                    if x != y:
                        mismatches.append(dict(turn=turn, index=index, field=field, position=position, B1=x, C=y))
                        break
    changed = {m["field"] for m in mismatches}
    return dict(
        same_prompts="prompt_ids" not in changed, same_outputs="output_ids" not in changed, mismatches=mismatches
    )
