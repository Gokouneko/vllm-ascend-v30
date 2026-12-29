# SPDX-License-Identifier: Apache-2.0
"""Pair an explicitly unverified timing arm with an exact full KV readback on identical inputs."""

from __future__ import annotations

import argparse
import json
from math import isfinite
from pathlib import Path

import g510_verify
import g511_verify
from g1_verify import require
from g510_plan import CONTROLS
from g535_model import profile

PREFIX = ("prefix_gather_ms", "prefix_broadcast_ms", "prefix_hash_ms", "prefix_ack_ms")


def _timing(trial, worker, turns):
    trace = worker.get("g512")
    expected = "batched" if trial["check"] == "drain" else trial["check"]
    split = trial["mode"] == "C"
    low_memory = trial.get("g536_low_memory") is True and split
    tensors = 2 * profile(trial).layers if split else 0
    checked = tensors if expected == "batched" else 0
    retained = checked if low_memory else tensors
    storage = ("cpu" if checked else "none") if low_memory else None
    require(
        expected in CONTROLS
        and (expected != "native") == split
        and isinstance(trace, dict)
        and trace.get("check") == expected
        and type(trace.get("retained_tensors")) is int
        and trace["retained_tensors"] == retained
        and trace.get("reference_storage") == storage
        and type(trace.get("checked_tensors")) is int
        and trace["checked_tensors"] == checked
        and worker.get("kv_checked") is bool(checked),
        "Incorrect G5.12 readback control or tensor coverage",
    )
    clocks = None
    if "prefix_phase" in trial:
        require(trace.get("prefix_phase") == trial["prefix_phase"], "Mismatched G5.24 worker prefix phase")
        if trial["prefix_phase"] == "append":
            clocks = worker.get("g516")
            require(isinstance(clocks, dict), "Missing G5.24 append clocks")
    times = g511_verify.phase_times(trace, checked, turns, append_clocks=clocks)
    release = trace.get("release_start_ns")
    require(
        type(release) is int
        and trace["check_start_ns"] <= release <= trace["check_end_ns"]
        and (not checked or trace["check_start_ns"] < release),
        "Invalid G5.12 readback or release interval",
    )
    prefix = trace.get("prefix")
    diagnostic = trial.get("prefix_audit", True)
    require(
        isinstance(prefix, dict)
        and set(prefix) == set(PREFIX)
        and all(type(v) in (int, float) and isfinite(v) and v >= 0 for v in prefix.values())
        and (prefix["prefix_hash_ms"] > 0) == diagnostic
        and (prefix["prefix_gather_ms"] > 0) == (split or diagnostic)
        and (prefix["prefix_broadcast_ms"] > 0) == split
        and (prefix["prefix_ack_ms"] > 0) == split,
        "Invalid G5.12 prefix timing",
    )
    times.update(prefix)
    times.update(
        reuse_compare_ms=(release - trace["check_start_ns"]) / 1e6,
        reuse_release_ms=(trace["check_end_ns"] - release) / 1e6,
        post_prime_ms=(turns["reuse"]["done_ns"] - turns["prime"]["last_ns"]) / 1e6,
    )
    return times


def _observe(root, spec, pool, trial, residents, active, task):
    data, traces = g511_verify.observe_readback(root, spec, pool, trial, residents, active, task, "g512", _timing)
    result, record, _ = data
    worker, _ = traces
    if trial.get("g536_low_memory") and trial["mode"] == "C":
        result["readback"]["reference_storage"] = worker["g512"]["reference_storage"]
    timing = result["timing"]
    remaining = timing["warm_ms"] - timing["setup_ms"] - sum(timing[k] for k in PREFIX)
    require(remaining >= -1e-6, "Prefix components exceed the observed warm interval")
    timing["prefix_other_ms"] = max(remaining, 0)
    result["readback"].update(
        retained_tensors=worker["g512"]["retained_tensors"],
        kv_checked=record["kv_checked"],
        reuse_hit=record["reuse_hit"],
    )
    return data, traces


def verify(root):
    report = g510_verify.verify_groups(root, "G512", CONTROLS, _observe)
    report["paired_full_checks"] = len(report["cases"])
    report["timing_only_trials"] = sum("no_readback" in case["arms"] for case in (*report["warmup"], *report["cases"]))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    report = verify(parser.parse_args().root)
    print(json.dumps(report, indent=2, allow_nan=False))
    raise SystemExit(0 if report["status"] == "G512_PASS" else 1)
