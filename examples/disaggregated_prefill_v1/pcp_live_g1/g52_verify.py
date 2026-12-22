# SPDX-License-Identifier: Apache-2.0
"""Verify concurrent fixed-group PCP against its native controls on a single host."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import g5_verify
from g1_verify import require
from g2_verify import _read
from g5_plan import resolve, topology, trial_dir
from g51_verify import _residency
from g52_plan import seed_for, waves


def _interval(folder, wave, trial, worker):
    """Check the owner-side forward interval against the barrier and the client clock."""
    ready = _read(folder / "g52-ready.json")
    arrival, start = worker.get("g52_ready_ns"), worker.get("mixed_start_ns")
    require(
        type(worker.get("g52_wave")) is int
        and worker["g52_wave"] == wave
        and all(type(x) is int and x > 0 for x in (arrival, start))
        and ready == dict(wave=wave, index=trial["index"], owner=trial["owner"], ready_ns=arrival)
        and all(type(v) is int for v in ready.values()),
        "G5.2 barrier receipt does not match the trial",
    )
    # G5 checked the duration. Recover integer nanoseconds before adding to the monotonic clock.
    end = start + round(worker["mixed_ms"] * 1_000_000)
    with (folder / "requests.jsonl").open() as stream:
        append = next(row for row in map(json.loads, filter(str.strip, stream)) if row["turn"] == "append")
    require(
        append["send_ns"] <= arrival <= start < end <= append["first_ns"],
        "G5.2 forward outside the append request window",
    )
    return arrival, start, end


def verify(root):
    spec = _read(root / "plan.json")
    sequence = waves(spec)
    summary = g5_verify.verify(root)
    indices = sorted(trial["index"] for wave in sequence for trial in wave)
    require(indices == list(range(len(summary["trials"]))), "Incomplete G5.2 wave coverage")
    pool, residents = topology(spec), {}
    results = []
    previous_end = 0
    for wave, group in enumerate(sequence):
        timings, prompts, prefixes = [], set(), set()
        for trial in group:
            folder = trial_dir(root, trial)
            route = resolve(pool, trial, trial["suffix"])
            _residency(folder, route, residents)
            worker = _read(folder / "worker.json")
            timings.append(_interval(folder, wave, trial, worker))
            prompts.add(worker["prompt_sha256"])
            prefixes.add(summary["trials"][trial["index"]]["prefix_sha256"])
        require(len(group) == len(prompts) == len(prefixes), "Repeated prompt or warm prefix across concurrent owners")
        arrivals, starts, ends = zip(*timings)
        require(previous_end <= min(arrivals), "G5.2 trials crossed wave boundaries")
        require(max(arrivals) <= min(starts), "A G5.2 forward began before all owners reached the barrier")
        previous_end = max(ends)
        # Only the common part of all forward intervals counts. Exclude the wait at the barrier.
        overlap = max(0, min(ends) - max(starts))
        results.append(
            dict(
                wave=wave,
                mode=group[0]["mode"],
                suffix=group[0]["suffix"],
                owners=[trial["owner"] for trial in group],
                trials=[trial["index"] for trial in group],
                seeds=[seed_for(spec, trial) for trial in group],
                start_offsets_ms=[(start - min(starts)) / 1e6 for start in starts],
                mixed_ms=[(end - start) / 1e6 for start, end in zip(starts, ends)],
                overlap_ms=overlap / 1e6,
            )
        )
    require(
        set(residents) == set(spec["devices"]) and len({pid for pid, _ in residents.values()}) == len(residents),
        "G5.2 requires one resident process per decoder",
    )
    pcp = [row for row in results if row["mode"] == "C"]
    require(pcp and sum(len(row["owners"]) for row in pcp) == summary["pcp_trials"], "Missing G5.2 PCP trials")
    overlapping = sum(row["overlap_ms"] > 0 for row in pcp)
    passed = summary["status"] == "G5_PASS" and overlapping == len(pcp)
    summary.update(
        status="G52_PASS" if passed else "G52_REVIEW",
        seed=spec["seed"],
        resident_decoders=len(residents),
        waves=results,
        pcp_waves=len(pcp),
        overlapping_pcp_waves=overlapping,
    )
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    report = verify(parser.parse_args().root)
    print(json.dumps(report, indent=2))
    raise SystemExit(0 if report["status"] == "G52_PASS" else 1)
