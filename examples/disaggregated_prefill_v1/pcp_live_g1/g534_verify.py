# SPDX-License-Identifier: Apache-2.0
"""Validate local, prefix-only and four-card trials, including standby evidence on all ranks."""

from __future__ import annotations

import argparse
import json
from math import isfinite
from pathlib import Path
from statistics import mean

import g520_verify
import g521_verify
import g533_windows
import g534_stats
from g1_verify import require
from g2_verify import LOCAL, _device, _read, _traffic
from g5_plan import details, trial_dir
from g5_verify import check_wake
from g51_verify import _residency
from g510_verify import _links
from g512_verify import PREFIX
from g513_verify import verify_repeats
from g514_verify import _transport
from g534_plan import ORDERS
from g535_model import profile


def _options(*rows):
    require(
        all(
            row.get("prepare_only") is True
            and row.get("prefix_method") == "packed"
            and row.get("prefix_audit") is False
            and row.get("poll_ms") == 1
            and row.get("hot_method") == "gather"
            for row in rows
        ),
        "Unexpected G5.34 standby protocol",
    )


def _prepare(folder, spec, trial, route, worker, turns, residents, active):
    """The main folder has passed all local-path checks, including zero append traffic."""
    path = folder / "prepare"
    warm, opened, owner = (_read(path / f"{key}.json") for key in ("warm", "open", "worker"))
    group = details(route)
    prime = _read(folder / "warm.json")["request"]
    _options(warm, opened, owner)
    _device(warm, owner, str(spec["model"]), route.owner)
    _device(owner, worker, str(spec["model"]), route.owner)
    require(
        trial["slot"] in ("warm1", "warm2")
        and worker["mode"] == "B1"
        and worker["width"] == 1
        and route.width == 4
        and opened["route"] == group
        and opened["request"] == warm["request"] == prime
        and warm["prefix_sha256"] is None,
        "G5.34 standby does not match the local request",
    )
    helpers = route.order[1:]
    for name in ("join", "warm", "helper", "wake"):
        require(
            set(path.glob(f"{name}-*.json")) == {path / f"{name}-{d}.json" for d in helpers},
            "Incomplete or unexpected G5.34 standby participants",
        )
    control = dict(trial, variant="resident", prefix_method="packed")
    waits = {}
    for rank, device in enumerate(route.order):
        row = _read(path / f"helper-{device}.json") if rank else owner
        _traffic(row, LOCAL)
        _transport(row["transport"], control, rank == 0)
        require(
            row["route"] == group
            and row["rank"] == rank
            and row["request"] == worker["request"]
            and row["prime_request"] == prime
            and row["prefix_sha256"] is None
            and type(row["warm_calls"]) is int
            and row["warm_calls"] == row["transport"]["data_calls"] + len(helpers)
            and "g515" not in row,
            "Wrong G5.34 prefix, rank or append traffic",
        )
        if not rank:
            continue
        join, ready, wake = (_read(path / f"{key}-{device}.json") for key in ("join", "warm", "wake"))
        _options(join, ready, row)
        _device(join, row, str(spec["model"]), device)
        check_wake(spec, trial, device, join, wake)
        start, seen = row["wait_start_ns"], row["entry_seen_ns"]
        require(
            join["route"] == group
            and ready["request"] == prime
            and ready["prefix_sha256"] is None
            and ready["transport"] == row["transport"]
            and type(row["retained_layers"]) is int
            and row["retained_layers"] == profile(spec).layers
            and type(start) is int
            and type(seen) is int
            and owner["warm_start_ns"]
            <= start
            <= turns["append"]["send_ns"]
            <= worker["g516"]["worker_entry_ns"]
            <= seen,
            "Invalid G5.34 helper standby or KV retention",
        )
        waits[str(device)] = (seen - start) / 1e6
    _residency(path, route, residents)
    links = _links(path, control, route, owner, active)
    require(all(link["reused"] for link in links), "G5.34 standby must use an existing communicator")
    start, end = owner["warm_start_ns"], owner["warm_end_ns"]
    require(
        type(start) is int
        and type(end) is int
        and turns["prime"]["send_ns"] <= start < end <= turns["prime"]["last_ns"]
        and end <= min(bg["send_ns"] for bg in turns["bg"]),
        "G5.34 preparation outside the first turn",
    )
    ms = (end - start) / 1e6
    prefix, transport = owner["prefix"], owner["transport"]
    require(
        set(prefix) == set(PREFIX)
        and all(type(v) in (float, int) and isfinite(v) and v >= 0 for v in prefix.values())
        and prefix["prefix_hash_ms"] == 0
        and prefix["prefix_gather_ms"] > 0
        and prefix["prefix_ack_ms"] > 0
        and transport["collective_ms"] <= prefix["prefix_broadcast_ms"] + 1e-5
        and sum(prefix.values()) + links[0]["setup_ms"] + transport["peer_wait_ms"] <= ms + 1e-5,
        "Inconsistent G5.34 preparation clocks",
    )
    return dict(warm_ms=ms, prefix=prefix, transport=transport, standby_ms=waits, links=links, hot_calls=0)


def _windows(turns, timing):
    if any(timing[k] is None for k in ("bg_pre16_ms", "bg_event16_ms", "bg_peak_contribution_ms")):
        return dict(excluded="Missing single-token timing")
    append = turns["append"]
    try:
        streams = [g533_windows.split_stream(row, append["send_ns"], append["first_ns"]) for row in turns["bg"]]
    except g533_windows.IncompleteWindow as exc:
        return dict(excluded=str(exc))
    values = {k: mean(s[k] for s in streams) for k in g533_windows.WIDTHS}
    g533_windows._verify(values, timing)
    return values


def _observe(root, spec, pool, trial, residents, active, task):
    data, traces = g521_verify._observe(root, spec, pool, trial, residents, active, task)
    result, _, turns = data
    folder = trial_dir(root, trial)
    timing = result["timing"]
    if trial["prepare_only"]:
        route = pool.route(trial["owner"], trial["suffix"])
        prep = _prepare(folder, spec, trial, route, traces[0], turns, residents, active)
        result["preparation"] = prep
        # The local receipt covers only the no-transfer path. Charge the real prefix once.
        info = prep["transport"]
        setup = prep["links"][0]["setup_ms"]
        timing.update(
            **prep["prefix"],
            local_warm_ms=timing["warm_ms"],
            warm_ms=prep["warm_ms"],
            setup_ms=setup,
            release_ms=prep["links"][0]["release_ms"],
            prefix_other_ms=max(0, prep["warm_ms"] - setup - sum(prep["prefix"].values())),
            prefix_collective_ms=info["collective_ms"],
            prefix_first_collective_ms=info["first_collective_ms"],
            prefix_rest_collective_ms=info["collective_ms"] - info["first_collective_ms"],
            prefix_prepare_ms=max(0, prep["prefix"]["prefix_broadcast_ms"] - info["collective_ms"]),
            prefix_peer_wait_ms=info["peer_wait_ms"],
        )
        timing["warm_plus_ttft_ms"] = timing["warm_ms"] + timing["append_ttft_ms"]
    else:
        require(not (folder / "prepare").exists(), "Unexpected standby receipts")
    if not trial["warmup"] and not trial["prefix_audit"]:
        result["append_prompt_sha256"] = turns["append"]["prompt_sha256"]
        result["windows"] = _windows(turns, timing)
    return data, traces


def verify(root):
    if _read(root / "plan.json").get("g535_moe"):
        raise ValueError("Use g535_verify.py for Qwen3-30B-A3B")
    return verify_repeats(
        root,
        "G534",
        _observe,
        orders=ORDERS,
        pairs=g534_stats.PAIRS,
        summarize=g534_stats.summarize,
        case_details=g520_verify._details,
        expected_cases=24,
        expected_groups=1,
        plan_flag="g534_control",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    report = verify(parser.parse_args().root)
    print(json.dumps(report, separators=(",", ":"), allow_nan=False))
    raise SystemExit(0 if report["status"] == "G534_PASS" else 1)
