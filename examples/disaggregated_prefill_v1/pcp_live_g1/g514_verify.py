# SPDX-License-Identifier: Apache-2.0
"""Reconcile prefix broadcasts on every rank and compare timed paths on matching tokens."""

from __future__ import annotations

import argparse
import json
from itertools import combinations
from math import isfinite
from pathlib import Path

import g59_verify
import g510_verify
import g512_verify
from g1_verify import require
from g2_verify import _read
from g5_plan import trial_dir
from g514_plan import SLOTS, TIMED
from g535_model import DENSE, profile

PREFIX_BYTES = 8192 * DENSE.kv_bytes_per_token


def _transport(row, trial, owner):
    method = trial["prefix_method"]
    model = profile(trial)
    require(
        isinstance(row, dict)
        and row.get("method") == method
        and all(type(row.get(k)) is int for k in ("data_bytes", "data_calls", "runs", "verified_layers"))
        and row["data_bytes"] == 8192 * model.kv_bytes_per_token
        and row["data_calls"] == (model.layers // 4 if method == "packed" else model.layers)
        and (1 <= row["runs"] <= 64 if owner and method != "indexed" else row["runs"] == 0)
        and row["verified_layers"] == (model.layers if owner and trial["prefix_audit"] else 0),
        "Invalid G5.14 prefix traffic or source verification",
    )
    clocks = ["first_collective_ms", "collective_ms"]
    if owner:
        clocks.append("peer_wait_ms")
    require(
        all(type(row.get(k)) in (int, float) and isfinite(row[k]) and row[k] >= 0 for k in clocks)
        and 0 < row["first_collective_ms"] <= row["collective_ms"],
        "Invalid G5.14 prefix clocks",
    )


def _observe(root, spec, pool, trial, residents, active, task):
    data, traces = g512_verify._observe(root, spec, pool, trial, residents, active, task)
    result, record, _ = data
    worker, _ = traces
    info = worker["g512"].get("transport")
    timing = result["timing"]
    result.update(prefix_audit=trial["prefix_audit"], prefix_method=trial["prefix_method"], transport=info)
    if trial["mode"] == "C":
        _transport(info, trial, True)
        for device in record["order"][1:]:
            peer = _read(trial_dir(root, trial) / f"warm-{device}.json")
            _transport(peer.get("transport"), trial, False)
    else:
        require(info is None, "Unexpected native prefix traffic")
    info = info or {}
    collective, first, wait = (info.get(k, 0) for k in ("collective_ms", "first_collective_ms", "peer_wait_ms"))
    require(
        collective <= timing["prefix_broadcast_ms"] + 1e-5 and wait <= timing["prefix_other_ms"] + 1e-5,
        "G5.14 nested timing exceeds parent interval",
    )
    # No extra device fences. The first synchronization and payload preparation precede the HCCL timer.
    timing.update(
        prefix_collective_ms=collective,
        prefix_first_collective_ms=first,
        prefix_rest_collective_ms=collective - first,
        prefix_prepare_ms=max(0, timing["prefix_broadcast_ms"] - collective),
        prefix_peer_wait_ms=wait,
    )
    return data, traces


def _pairs(rows, slots):
    pairs = {}
    for a, b in combinations(slots, 2):
        pair = g59_verify._paired(rows, a, b)
        if b == "audit":
            del pair["timing"]
        pairs[f"{a}_vs_{b}"] = pair
    return pairs


def _report(cases, *, label, variants):
    review, compatible = set(), True
    by_length = {}
    for length in (2048, 4096):
        rows = [case for case in cases if case["suffix"] == length]
        require(len(rows) == 12, "Wrong G5.14 input count")
        pairs = _pairs(rows, variants)
        by_length[str(length)] = dict(cases=len(rows), pairs=pairs)
        for key, pair in pairs.items():
            for turn, scores in pair["quality"].items():
                if scores["lost"]:
                    review.add(f"{key}_{turn}_lost")
                if not scores["both_correct"] + scores["lost"]:
                    review.add(f"{key}_{turn}_no_correct_reference")
    for case in cases:
        for key, pair in case["comparisons"].items():
            if not all(pair["same_inputs"].values()):
                review.add("different_inputs")
            if not pair["same_outputs"]:
                compatible = False
                if not key.startswith("native_vs_"):
                    reason = "exchange_trajectory_changed" if label == "G515" else "prefix_trajectory_changed"
                    review.add("audit_trajectory_changed" if key.endswith("_audit") else reason)
    status = f"{label}_REVIEW" if review else f"{label}_PASS" if compatible else f"{label}_CANDIDATE"
    return dict(
        status=status,
        review_reasons=sorted(review),
        by_length=by_length,
        cases=cases,
        by_owner={
            str(d): _pairs([c for c in cases if c["owner"] == d], variants[:-1])
            for d in sorted({c["owner"] for c in cases})
        },
    )


def verify(root):
    report = g510_verify.verify_groups(root, "G514", SLOTS, _observe, match_tokens=True, summarize=_report)
    report.pop("measured_trials")
    n = len(report["cases"])
    report.update(timing_trials=n * len(TIMED), audit_trials=n, prefix_match_basis="tokens")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    report = verify(parser.parse_args().root)
    print(json.dumps(report, indent=2, allow_nan=False))
    raise SystemExit(0 if report["status"] == "G514_PASS" else 1)
