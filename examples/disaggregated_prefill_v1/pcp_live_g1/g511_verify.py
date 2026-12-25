# SPDX-License-Identifier: Apache-2.0
"""Audit readback before reuse and measure its contribution to reuse TTFT on one host."""

from __future__ import annotations

import argparse
import json
from math import isclose
from pathlib import Path

import g510_verify
import review_g510
from g1_verify import LAYERS, require
from g510_plan import CHECKS


def _timing(trial, worker, turns):
    # The experiment uses a single host and time.monotonic_ns() on both sides.
    trace = worker.get("g511")
    expected = "serial" if trial["check"] == "drain" else trial["check"]
    count = 2 * LAYERS if trial["mode"] == "C" else 0
    require(
        isinstance(trace, dict)
        and trace.get("check") == expected
        and (expected == "native") == (count == 0)
        and type(trace.get("checked_tensors")) is int
        and trace["checked_tensors"] == count
        and worker.get("kv_checked") is bool(count),
        "Incorrect G5.11 readback method or coverage",
    )
    return phase_times(trace, count, turns)


def phase_times(trace, count, turns, *, append_clocks=None):
    keys = ("warm_start_ns", "warm_end_ns", "check_start_ns", "check_end_ns")
    require(all(type(trace.get(key)) is int for key in keys), "Missing or invalid readback clock")
    begin, end, start, stop = (trace[key] for key in keys)
    prime, reuse = turns["prime"], turns["reuse"]
    if append_clocks is None:
        in_window = prime["send_ns"] <= begin < end <= prime["last_ns"]
    else:
        append = turns["append"]
        entry = append_clocks.get("worker_entry_ns")
        mixed = append_clocks.get("mixed_start_ns")
        in_window = (
            type(entry) is int
            and type(mixed) is int
            and prime["last_ns"]
            <= append["send_ns"]
            <= entry
            <= begin
            < end
            <= mixed
            <= append["first_ns"]
            <= reuse["send_ns"]
        )
    require(
        in_window
        and prime["last_ns"] <= reuse["send_ns"] <= start <= stop <= reuse["first_ns"]
        and (not count or stop > start),
        "Prefix or KV verification outside its client window",
    )
    times = review_g510.decompose(turns)
    times.update(
        warm_ms=(end - begin) / 1e6,
        reuse_before_check_ms=(start - reuse["send_ns"]) / 1e6,
        reuse_check_ms=(stop - start) / 1e6,
        reuse_after_check_ms=(reuse["first_ns"] - stop) / 1e6,
    )
    times["reuse_ttft_minus_check_ms"] = times["reuse_ttft_ms"] - times["reuse_check_ms"]
    return times


def _observe(root, spec, pool, trial, residents, active, task):
    return observe_readback(root, spec, pool, trial, residents, active, task, "g511", _timing)


def observe_readback(root, spec, pool, trial, residents, active, task, stage, measure):
    data, traces = g510_verify._observe(root, spec, pool, trial, residents, active, task)
    result, record, turns = data
    worker, _ = traces
    timing = result["timing"]
    timing.update(measure(trial, worker, turns))
    require(timing["warm_ms"] >= timing["setup_ms"], "Communicator setup exceeded prefix preparation")
    if timing["bg_peak_contribution_ms"] is not None:
        require(
            isclose(timing["bg_peak_contribution_ms"] + timing["bg_other_contribution_ms"], timing["bg_tpot_mean_ms"]),
            "Background TPOT components did not reconcile",
        )
    result["readback"] = {key: worker[stage][key] for key in ("check", "checked_tensors")}
    return (result, record, turns), traces


def verify(root):
    return g510_verify.verify_groups(root, "G511", CHECKS, _observe)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    report = verify(parser.parse_args().root)
    print(json.dumps(report, indent=2, allow_nan=False))
    raise SystemExit(0 if report["status"] == "G511_PASS" else 1)
