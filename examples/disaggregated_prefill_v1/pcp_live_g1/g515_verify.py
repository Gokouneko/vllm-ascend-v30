# SPDX-License-Identifier: Apache-2.0
"""Verify a fixed prefix protocol, marker polling, and layer fences on every participating rank."""

from __future__ import annotations

import argparse
import json
import re
from math import isclose, isfinite
from pathlib import Path

import g510_verify
import g514_verify
from g1_verify import require
from g2_verify import _read
from g5_plan import trial_dir
from g514_plan import HOT, hot_settings
from g535_model import profile

CLOCKS = ("ids_exchange_ms", "kv_exchange_ms", "hidden_exchange_ms")


def check_settings(trial, *rows, repeated=False, collective=False, projections=False, stock=False, widths=False):
    if widths:
        if "prefix_phase" in trial:
            from g524_plan import projection_settings
        else:
            from g521_plan import projection_settings

        expected = projection_settings(trial)
    elif stock:
        from g520_plan import projection_settings

        expected = projection_settings(trial)
    elif projections:
        from g518_plan import projection_settings

        expected = projection_settings(trial)
    else:
        expected = hot_settings(trial["slot"], repeated=repeated, collective=collective)
    require(
        all(
            row.get("hot_method") == expected["hot_method"]
            and type(row.get("poll_ms")) is int
            and row["poll_ms"] == expected["poll_ms"]
            and row.get("prefix_method") == ("native" if expected["hot_method"] == "native" else "packed")
            for row in (trial, *rows)
        ),
        "G5.15 polling or transport mismatch",
    )


def check_exchange(worker, trial, width):
    method = trial["hot_method"]
    if width == 1:
        require(method == "native" and "g515" not in worker, "Unexpected G5.15 native traffic")
        return
    info = worker.get("g515")
    layers = profile(trial).layers
    require(
        method in ("serial", "layer", "gather")
        and isinstance(info, dict)
        and info.get("method") == method
        and all(type(info.get(k)) is int for k in ("kv_calls", "layers", "kv_syncs"))
        and info["layers"] == layers
        and layers * width == worker["calls"] - 2
        and info["kv_calls"] == layers * (1 if method == "gather" else width)
        and info["kv_syncs"] == 2 * layers * (width if method == "serial" else 1),
        "Incorrect G5.15 KV synchronization or collective count",
    )
    if method == "gather" and trial["prefix_audit"]:
        digest = info.get("gathered_sha256")
        require(isinstance(digest, str) and re.fullmatch(r"[0-9a-f]{64}", digest), "Missing G5.17 gathered KV digest")
    else:
        require("gathered_sha256" not in info, "Unexpected G5.17 gathered KV digest")
    require(
        all(type(info.get(k)) in (int, float) and isfinite(info[k]) and info[k] >= 0 for k in CLOCKS)
        and type(worker.get("exchange_ms")) in (int, float)
        and isclose(sum(info[k] for k in CLOCKS), worker["exchange_ms"], abs_tol=1e-6)
        and info["kv_exchange_ms"] > 0,
        "Invalid G5.15 exchange timings",
    )


def _observe(root, spec, pool, trial, residents, active, task):
    data, traces = g514_verify._observe(root, spec, pool, trial, residents, active, task)
    result, record, _ = data
    worker, _ = traces
    info = worker.get("g515", {})
    timing = result["timing"]
    require(timing["mixed_ms"] >= timing["exchange_ms"], "G5.15 exchange outside mixed forward")
    timing.update({k: info.get(k, 0) for k in CLOCKS})
    timing["mixed_excluding_exchange_ms"] = timing["mixed_ms"] - timing["exchange_ms"]
    receipts = {}
    if trial["mode"] == "C":
        receipts[str(record["owner"])] = info
        for d in record["order"][1:]:
            receipts[str(d)] = _read(trial_dir(root, trial) / f"helper-{d}.json")["g515"]
    if trial["hot_method"] == "gather":
        # verify_trial has already checked the actual digests across all ranks.
        for receipt in receipts.values():
            receipt.pop("gathered_sha256", None)
        result["gather_checked"] = trial["prefix_audit"]
    result.update(poll_ms=trial["poll_ms"], hot_method=trial["hot_method"], exchange_by_device=receipts)
    return data, traces


def verify(root):
    report = g510_verify.verify_groups(
        root, "G515", (*HOT, "audit"), _observe, match_tokens=True, summarize=g514_verify._report
    )
    report.pop("measured_trials")
    n = len(report["cases"])
    report.update(timing_trials=n * len(HOT), audit_trials=n, prefix_match_basis="tokens")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    report = verify(parser.parse_args().root)
    print(json.dumps(report, indent=2, allow_nan=False))
    raise SystemExit(0 if report["status"] == "G515_PASS" else 1)
