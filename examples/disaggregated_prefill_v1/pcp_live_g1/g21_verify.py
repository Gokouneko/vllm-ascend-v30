# SPDX-License-Identifier: Apache-2.0
"""Offline verification of bracketed G2.1 runs, using process-shared monotonic time on one host."""

from __future__ import annotations

import json
import math
from pathlib import Path

from g1_verify import LAYERS, require
from g2_audit import compare_rows, validate_rows
from g2_verify import INVALID, MIXED, _arm, _read
from g21_metrics import compare_metrics, summarize
from g21_runtime import DEFERRED, LABELS, arm_label, mode_for


def _trace(record):
    trace = record["broadcasts"]
    wait, wall = trace["exchange_ms"], trace["wall_ms"]
    require(
        len(wait) == len(wall) == MIXED[0]
        and all(type(t) in (int, float) and math.isfinite(t) and t >= 0 for t in wait + wall)
        and all(a <= b + 0.01 for a, b in zip(wait, wall))
        and math.isclose(sum(wait), record["exchange_ms"], abs_tol=0.001),
        "Invalid 58-call mixed broadcast trace",
    )
    # HCCL times are local waits, including peer readiness. Never add endpoint totals.
    by_layer = [a + b for a, b in zip(wait[1:-1:2], wait[2:-1:2])]
    return dict(
        ids_ms=wait[0],
        d_to_h_kv_ms=sum(wait[1:-1:2]),
        h_to_d_kv_ms=sum(wait[2:-1:2]),
        last_hidden_ms=wait[-1],
        first_layer_ms=by_layer[0],
        max_layer_ms=max(by_layer),
        max_layer=by_layer.index(max(by_layer)),
        total_wall_ms=sum(wall),
    )


def _timing(record, label, turns, *, helper=False):
    split = mode_for(label) == "C"
    deferred = label in DEFERRED
    phase = "reuse" if deferred else "mixed" if split else "none"
    start, end = record["teardown_start_ns"], record["teardown_end_ns"]
    require(
        record["g21_label"] == label
        and record["teardown_phase"] == phase
        and type(start) is type(end) is int
        and 0 < start <= end
        and math.isclose((end - start) / 1e6, record["teardown_ms"], abs_tol=1e-6),
        f"{label} incorrect teardown timing or arm",
    )
    append, reuse = turns["append"], turns["reuse"]
    if not helper:
        mixed = record["mixed_start_ns"]
        require(
            type(mixed) is int
            and append["send_ns"] <= mixed
            and mixed + round(record["mixed_ms"] * 1e6) <= min(start, append["first_ns"]),
            "D mixed forward outside append TTFT",
        )
    if deferred:
        # validate_rows has already checked every stream ended before the reuse request.
        require(start >= reuse["send_ns"], "Link released before the reuse request")
        if not helper:
            require(end <= reuse["first_ns"], "D release outside reuse TTFT")
    else:
        require(
            append["send_ns"] <= start and (start < reuse["send_ns"] if helper else end <= append["first_ns"]),
            "Inline release outside the append step",
        )


def _protocol(folder, label, arm, turns):
    d, h = arm["worker"], arm["helper"]
    _timing(d, label, turns)
    release = folder / "release.json"
    require(release.exists() == (label in DEFERRED), "Missing or unexpected release marker")
    if h is None:
        require("broadcasts" not in d, "Unexpected baseline broadcasts")
        return
    _timing(h, label, turns, helper=True)
    d["broadcast_summary"] = _trace(d)
    h["broadcast_summary"] = _trace(h)
    if label in DEFERRED:
        require(
            h["release_request"] == d["reuse_request"]
            and _read(release) == dict(label=label, request=d["request"], reuse_request=d["reuse_request"]),
            "Mismatched release and reuse request",
        )
    warm = arm["warm_helper"]
    if label == "C2":
        require(
            warm["rehearsal_counts"] == [2048] * LAYERS
            and type(warm["rehearsal_ms"]) in (int, float)
            and 0 < warm["rehearsal_ms"] <= warm["warm_ms"],
            "Missing or invalid H rehearsal",
        )
    else:
        require("rehearsal_counts" not in warm and "rehearsal_ms" not in warm, "Unexpected H rehearsal")


def _measure(folder, config, label):
    require(arm_label(folder) == label, "Incorrect G2.1 label")
    rows = [json.loads(line) for line in (folder / "requests.jsonl").read_text().splitlines() if line.strip()]
    turns = validate_rows(rows, config, folder.name)
    arm = _arm(folder, config, rows, turns)
    _protocol(folder, label, arm, turns)
    metrics = summarize(rows)
    d, h = arm["worker"], arm["helper"] or {}
    inline = d["teardown_ms"] if d["teardown_phase"] == "mixed" else 0
    metrics.update(
        d_mixed_ms=d["mixed_ms"],
        d_teardown_ms=d["teardown_ms"],
        d_inline_teardown_ms=inline,
        d_mixed_plus_inline_ms=d["mixed_ms"] + inline,
        d_exchange_ms=d["exchange_ms"],
        d_warm_ms=arm["warm"]["warm_ms"],
        h_rehearsal_ms=(arm["warm_helper"] or {}).get("rehearsal_ms", 0),
        h_forward_ms=h.get("forward_ms"),
        h_exchange_ms=h.get("exchange_ms"),
        h_teardown_ms=h.get("teardown_ms"),
    )
    # Model identity was checked against the local config. Avoid exporting site paths.
    for key in ("warm", "worker", "helper", "warm_helper"):
        if arm[key]:
            arm[key].pop("model")
    return turns, arm, metrics


def verify(out: Path, completed=None):
    """Partial output can be inspected after an interrupted run but never earns a PASS."""
    labels = LABELS if completed is None else tuple(completed)
    report = dict(status="G21_FAIL", errors={}, order=list(labels), metrics={}, arms={}, outputs={}, contrasts={})
    try:
        require(labels and labels == LABELS[: len(labels)], "Unexpected experiment order")
        config = _read(out / "config.json")
    except INVALID as exc:
        report["errors"]["config"] = str(exc)
        return report

    turns, sessions = {}, set()
    for label in labels:
        try:
            folder = out / label / mode_for(label)
            t, arm, metrics = _measure(folder, config, label)
            require(t["prime"]["session"] not in sessions, "Duplicated run across arms")
            sessions.add(t["prime"]["session"])
            if "B1" in turns and label != "B1":
                b = report["arms"]["B1"]
                require(arm["worker"]["vocab_size"] == b["worker"]["vocab_size"], "Different model vocabularies")
                same = compare_rows(turns["B1"], t)
                same["same_warm_prefix"] = b["warm"]["prefix_sha256"] == arm["warm"]["prefix_sha256"]
                report["outputs"][label] = same
            turns[label] = t
            report["arms"][label] = arm
            report["metrics"][label] = metrics
        except INVALID as exc:
            report["errors"][label] = str(exc)

    if report["errors"]:
        return report
    if labels != LABELS:
        report["status"] = "G21_PARTIAL"
        return report
    if any(not (v["same_prompts"] and v["same_outputs"] and v["same_warm_prefix"]) for v in report["outputs"].values()):
        report["status"] = "G21_REVIEW"
        return report
    metrics = report["metrics"]
    for left, right in (
        ("B1", "B2"),
        ("B1", "C0"),
        ("C0", "C1"),
        ("C1", "C2"),
        ("B1", "C1"),
        ("B1", "C2"),
        ("B2", "C1"),
        ("B2", "C2"),
    ):
        report["contrasts"][f"{right}_minus_{left}"] = compare_metrics(metrics[left], metrics[right])
    report["status"] = "G21_PASS"
    return report
