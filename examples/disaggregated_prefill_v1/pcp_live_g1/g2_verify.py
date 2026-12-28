# SPDX-License-Identifier: Apache-2.0
"""Audit one mixed append per arm using only the saved client, scheduler and worker records."""

from __future__ import annotations

import json
import math
from pathlib import Path

import g2_metrics
from g1_verify import LAYERS, TURNS, digest, require
from g2_audit import compare_rows, validate_rows
from g2_client import validate_suffix

KV_BYTES_PER_TOKEN = LAYERS * 2 * 8 * 128 * 2
WARM = (LAYERS + 1, 8192 * KV_BYTES_PER_TOKEN, 8)
HALF_BYTES = 2048 * KV_BYTES_PER_TOKEN
LOCAL = (0, 0, 0)
INVALID = (OSError, ValueError, KeyError, IndexError, TypeError, AttributeError, OverflowError)


def mixed_traffic(suffix):
    """D sends int64 suffix IDs and low-half KV, then receives high-half KV and one BF16 hidden row."""
    validate_suffix(suffix)
    half = suffix // 2
    kv = half * KV_BYTES_PER_TOKEN
    return 2 * LAYERS + 2, kv + half * 8, kv + 2048 * 2


MIXED = mixed_traffic(4096)


def _read(path):
    return json.loads(path.read_text())


def _identity(engine_id, row):
    return isinstance(engine_id, str) and any(row[k] in engine_id for k in ("request_id", "response_id"))


def _match(edges, kind):
    """Find a perfect matching, allowing identical tokens in distinct background streams."""
    assigned = {}

    def assign(index, seen):
        for candidate in edges[index]:
            if candidate not in seen:
                seen.add(candidate)
                if candidate not in assigned or assign(assigned[candidate], seen):
                    assigned[candidate] = index
                    return True
        return False

    require(all(assign(i, set()) for i in range(len(edges))), f"Unmatched background {kind}")


def _background(worker, turns, *, final=True):
    bg = turns["bg"]
    n = len(bg)
    peers = worker["peers"]
    require(len(peers) == len(set(peers)) == n, "Missing or duplicate scheduler peers")
    _match([[i for i, row in enumerate(bg) if _identity(rid, row)] for rid in peers], "request IDs")
    # The runner can permute the decodes relative to the scheduler. Check the token
    # trajectories separately, without claiming to know which permutation it chose.
    lengths, ids, top = worker["decode_lengths"], worker["decode_ids"], worker["top1"]
    require(
        len(lengths) == len(ids) == n
        and len(top) in (n, n + 1)
        and (not final or (len(top) == n + 1 and top[-1] == turns["append"]["output_ids"][0]))
        and all(type(v) is int for v in lengths + ids + top),
        "Wrong mixed decode or append sampler rows",
    )
    observed = [[] for _ in range(n)]
    for i, row in enumerate(bg):
        tokens = row["prompt_ids"] + row["output_ids"]
        before = sum(k for t, k in row["chunks"] if t < turns["append"]["send_ns"])
        for j, length in enumerate(lengths):
            if row["prompt_tokens"] + before <= length < len(tokens) and (tokens[length - 1], tokens[length]) == (
                ids[j],
                top[j],
            ):
                observed[j].append(i)
    _match(observed, "token trajectories")


def _check_shadow(shadow, turns, *, suffix=4096, steps=1):
    require(len(shadow) == 2, "Expected both append and reuse scheduler observations")
    by_id = {r["request_id"]: r for r in shadow}
    # The scheduler logs its own 2048-token threshold even when G3 forces a shorter split.
    # Only the first scheduling decision is logged. Later chunks resume a running request.
    chunk = suffix // steps
    candidate = steps == 1 and suffix >= 2048
    for name, hit, size, peers, owner, reason in (
        (
            "append",
            8192,
            chunk,
            len(turns["bg"]),
            suffix // 256 * 128 if candidate else chunk,
            "partial_or_padded" if steps > 1 else "candidate" if candidate else "short",
        ),
        ("reuse", 8192 + suffix, 128, 0, 128, "short"),
    ):
        row = turns[name]
        obs = by_id.get(row["request_id"], {})
        prompt = hit + (suffix if name == "append" else size)
        expected = dict(
            round=row["round"],
            local_hit=hit,
            start=hit,
            scheduled=size,
            prompt=prompt,
            block=128,
            generating_peers=peers,
            would_owner=owner,
            would_helper=size - owner,
            reason=reason,
        )
        require(
            row["prompt_tokens"] == prompt
            and all(obs.get(k) == v for k, v in expected.items())
            and type(obs.get("step")) is int,
            f"Bad {name} scheduler observation",
        )
    require(
        by_id[turns["append"]["request_id"]]["step"] + steps <= by_id[turns["reuse"]["request_id"]]["step"],
        "Out-of-order scheduler observations",
    )


def _device(warm, active, model, device):
    require(
        warm["model"] == active["model"] == model
        and warm["visible"] == active["visible"] == str(device)
        and all(type(active[k]) is int and active[k] > 0 and warm[k] == active[k] for k in ("group_id", "pid")),
        "Worker model, device, process or group mismatch",
    )


def _traffic(record, expected, *timings):
    actual = [record[k] for k in ("calls", "tx_bytes", "rx_bytes")]
    require(all(type(n) is int for n in actual) and tuple(actual) == expected, "Wrong collective counts or bytes")
    for key in ("exchange_ms", *timings):
        value = record[key]
        require(type(value) in (int, float) and math.isfinite(value) and value >= 0, f"Invalid {key}")
    require(expected != LOCAL or record["exchange_ms"] == 0, "Unexpected B1 exchange")


def _counts(worker, rows, *, layers=LAYERS):
    require(
        worker["counts"] == [rows] * layers and all(type(x) is int for x in worker["counts"]),
        "Unexpected per-layer physical query count",
    )


def _arm(folder, cfg, rows, turns, *, resident=None, suffix=4096, layout=None):
    mixed = mixed_traffic(suffix)
    half = suffix // 2
    warm = _read(folder / "warm.json")
    worker = _read(folder / "worker.json")
    mode = worker["mode"] if folder.name == "AUTO" else folder.name
    require(mode in ("B1", "C") and (folder.name != "AUTO" or resident is not None), "Invalid worker mode")
    split = mode == "C"
    shadow = _read(folder / "shadow.json")
    _check_shadow(shadow, turns, suffix=suffix)
    _device(warm, worker, cfg["model"], cfg["d_device"])
    first = resident is None or warm["request"] == resident["request"]
    _traffic(warm, WARM if split and first else LOCAL, "warm_ms")
    _traffic(worker, mixed if split else LOCAL, "mixed_ms", "teardown_ms")
    _counts(worker, len(turns["bg"]) + (half if split else suffix))
    prefix = warm["prefix_sha256"]
    require(len(prefix) == 64 and len(bytes.fromhex(prefix)) == 32, "Bad prefix hash")
    append = turns["append"]
    require(worker.get("layout") == layout, "Wrong worker partition")
    offset = 8192 + (half // 2 if layout == "Z" else half)
    require(
        warm["mode"] == folder.name
        and worker["mode"] == mode
        and _identity(warm["request"], turns["prime"])
        and _identity(worker["request"], append)
        and _identity(worker["reuse_request"], turns["reuse"])
        and worker["prompt_sha256"] == append["prompt_sha256"]
        and worker["suffix_ids_sha256"] == digest(append["prompt_ids"][offset : offset + half]),
        "Mismatched worker request, prompt or suffix",
    )
    require(
        worker["scheduled"] == suffix + len(turns["bg"])
        and worker["reuse_hit"] == 8192 + suffix
        and worker["committed"] is True
        and worker["warm_pages_match"] is True
        and worker["kv_checked"] is split,
        "Missing full mixed schedule, warm residency, commit or reuse evidence",
    )
    require(
        type(worker["vocab_size"]) is int
        and all(max(r["prompt_ids"] + r["output_ids"]) < worker["vocab_size"] for r in rows),
        "Token outside model vocabulary",
    )
    _background(worker, turns)
    helper = warm_helper = None
    for name in ("helper", "warm_helper"):
        expected = split and (name == "helper" or resident is None)
        require((folder / f"{name}.json").is_file() == expected, f"Missing or unexpected {name}")
    if split:
        helper = _read(folder / "helper.json")
        require(helper.get("layout") == layout, "Wrong helper partition")
        warm_helper = _read(folder / "warm_helper.json") if resident is None else resident
        _device(warm_helper, helper, cfg["model"], cfg["helper_device"])
        _traffic(warm_helper, (WARM[0], WARM[2], WARM[1]), "warm_ms")
        _traffic(helper, (mixed[0], mixed[2], mixed[1]), "forward_ms")
        _counts(helper, half)
        require(
            helper["visible"] != worker["visible"]
            and helper["pid"] != worker["pid"]
            and warm_helper["helper_model"] is True
            and helper["helper_model"] is True
            and warm_helper["request"] == (warm["request"] if resident is None else warm["source_request"])
            and warm_helper["prefix_sha256"] == prefix
            and helper["request"] == worker["request"]
            and helper["prompt_sha256"] == worker["prompt_sha256"]
            and helper["token_sha256"] == worker["suffix_ids_sha256"],
            "Inconsistent helper identity, warm prefix or append",
        )
    keys = ("turn", "index", "request_id", "response_id", "prompt_sha256", "output_sha256", "final_route")
    compact = [{k: r[k] for k in keys} for r in [*(turns[t] for t in TURNS), *turns["bg"]]]
    return dict(worker=worker, warm=warm, helper=helper, warm_helper=warm_helper, shadow=shadow, turns=compact)


def verify(out: Path):
    """PASS means controlled execution with matching greedy outputs, regardless of speed."""
    report = dict(status="G2_FAIL", errors={}, metrics={}, arms={}, contrast=None, outputs=None)
    rows, turns = {}, {}
    try:
        config = _read(out / "config.json")
    except INVALID as exc:
        report["errors"]["config"] = str(exc)
        return report
    for mode in ("B1", "C"):
        folder = out / mode
        try:
            rows[mode] = [
                json.loads(line) for line in (folder / "requests.jsonl").read_text().splitlines() if line.strip()
            ]
            turns[mode] = validate_rows(rows[mode], config, mode)
            report["metrics"][mode] = g2_metrics.summarize(rows[mode])
            report["arms"][mode] = _arm(folder, config, rows[mode], turns[mode])
        except INVALID as exc:
            report["errors"][mode] = str(exc)
    if report["errors"]:
        return report
    b1, c = (report["arms"][m] for m in ("B1", "C"))
    if b1["worker"]["vocab_size"] != c["worker"]["vocab_size"]:
        report["errors"]["comparison"] = "Different model vocabularies"
        return report
    outputs = compare_rows(turns["B1"], turns["C"])
    outputs["same_warm_prefix"] = b1["warm"]["prefix_sha256"] == c["warm"]["prefix_sha256"]
    report["outputs"] = outputs
    contrast = g2_metrics.compare(rows["B1"], rows["C"])
    report["contrast"] = contrast
    if not (outputs["same_prompts"] and outputs["same_outputs"] and outputs["same_warm_prefix"]):
        contrast["errors"].append("Warm prefix, prompt or generated tokens differ; timing attribution withheld")
        contrast.update(valid=False, delta_ms=None, pairs=[])
        report["status"] = "G2_REVIEW"
    elif contrast["valid"]:
        report["status"] = "G2_PASS"
    else:
        report["errors"]["comparison"] = "Invalid timing contrast"
    return report
