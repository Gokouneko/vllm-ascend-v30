# SPDX-License-Identifier: Apache-2.0
"""Validate G5.30 profiles and keep their timing separate from uninstrumented early controls."""

from __future__ import annotations

import argparse
import json
from math import isfinite
from pathlib import Path
from statistics import mean, median

import g526_verify
from g1_verify import LAYERS, require
from g2_verify import _read
from g5_plan import trial_dir
from g526_plan import step_folders
from g530_plan import DEVICE_STAGES, profile_slot, selected_layers

SCHEDULES = ("single", "chunked")
METRICS = (
    "append_ttft_ms",
    "mixed_ms",
    "exchange_ms",
    "mixed_other_ms",
    "bg_append_max_gap_ms",
    "bg_tpot_mean_ms",
    "full_adjusted_tpot_ms",
)
HOST = ("kv_pre_sync_ms", "kv_exchange_ms", "kv_other_ms")


def _time(value):
    return type(value) in (int, float) and isfinite(value) and value >= 0


def _check(row, layers):
    if not layers:
        require("g530" not in row, "Unexpected probes on a control or audit")
        return None
    probe = row.get("g530")
    wire = row["g515"]
    require(
        isinstance(probe, dict)
        and probe["layers"] == layers
        and probe["kv_calls"] == wire["kv_calls"] == LAYERS
        and wire["kv_syncs"] == 2 * LAYERS
        and wire["method"] == "gather",
        "Missing or mismatched G5.30 probe",
    )
    events = probe["device_ms"]
    require(
        set(events) == set(DEVICE_STAGES)
        and all(isinstance(seq, list) and len(seq) == len(layers) and all(map(_time, seq)) for seq in events.values()),
        "Incomplete device intervals",
    )
    outer, fence, exchange = probe["kv_outer_ms"], probe["kv_pre_sync_ms"], wire["kv_exchange_ms"]
    require(
        all(map(_time, (outer, fence, exchange))) and fence + exchange <= outer + 1e-6,
        "Invalid KV host interval accounting",
    )
    if not row.get("rank"):
        require(outer <= row["mixed_ms"] + 1e-6, "KV intervals exceed owner forward")
    return dict(device_ms=events, kv_pre_sync_ms=fence, kv_exchange_ms=exchange, kv_other_ms=outer - fence - exchange)


def _profiles(root, spec, trials):
    require(spec.get("g530_profile") is True, "Missing G5.30 plan")
    result = {}
    for trial in trials:
        layers = selected_layers(spec, trial)
        steps = []
        for path in step_folders(trial_dir(root, trial), trial):
            owner = _read(path / "worker.json")
            order = owner["route"]["order"]
            rows = [owner] + [_read(path / f"helper-{d}.json") for d in order[1:]]
            ranks = [_check(row, layers) for row in rows]
            if layers:
                require(
                    len(order) == 4
                    and order[0] == trial["owner"]
                    and all(r.get("rank", 0) == rank for rank, r in enumerate(rows)),
                    "Wrong profile ranks",
                )
                steps.append(ranks)
        if layers and not trial["warmup"]:
            result[trial["index"]] = dict(layers=layers, order=order, steps=steps)
    require(len(result) == 12, "Expected one instrumented arm per case")
    return result


def _metrics(arm):
    timing = arm["timing"]
    values = {k: timing[k] for k in METRICS if k != "mixed_other_ms"}
    return dict(**values, mixed_other_ms=timing["mixed_ms"] - timing["exchange_ms"])


def _case(left, right, profiles):
    key = ("owner", "seed", "iteration")
    require(all(left[k] == right[k] for k in key), "Mismatched G5.30 case")
    slot = profile_slot(left["iteration"])
    control = "early2" if slot == "early1" else "early1"
    row = dict(owner=left["owner"], seed=left["seed"], probe_slot=slot, control_slot=control)
    for name, case in zip(SCHEDULES, (left, right)):
        measured, plain = (case["arms"][k] for k in (slot, control))
        sample = profiles[name][measured["index"]]
        require(
            plain["index"] not in profiles[name] and len(sample["steps"]) == (1 if name == "single" else 2),
            "Missing control or wrong G5.30 step count",
        )
        row[name] = dict(probe=_metrics(measured), control=_metrics(plain), **sample)
    require(all(row["single"][k] == row["chunked"][k] for k in ("layers", "order")), "Layer or device pairing changed")
    return row


def _paired(pairs):
    values = [right - left for left, right in pairs if left is not None and right is not None]
    return dict(
        n=len(values),
        median_delta=median(values) if values else None,
        mean_delta=mean(values) if values else None,
        lower=sum(d < 0 for d in values),
    )


def _rank_total(sample, rank, key):
    rows = [step[rank] for step in sample["steps"]]
    if key in DEVICE_STAGES:
        # Average the same sampled layers per case. Each layer's two sequential steps are summed first.
        return sum(mean(row["device_ms"][key]) for row in rows)
    return sum(row[key] for row in rows)


def _summary(cases):
    def compare(left, right):
        return {k: _paired([(left(c)[k], right(c)[k]) for c in cases]) for k in METRICS}

    ranks = {}
    for rank in range(4):

        def phases(keys, r=rank):
            return {
                k: _paired([(_rank_total(c["single"], r, k), _rank_total(c["chunked"], r, k)) for c in cases])
                for k in keys
            }

        ranks[str(rank)] = dict(host_ms=phases(HOST), device_per_sampled_layer_ms=phases(DEVICE_STAGES))
    return dict(
        control=compare(lambda c: c["single"]["control"], lambda c: c["chunked"]["control"]),
        probe=compare(lambda c: c["single"]["probe"], lambda c: c["chunked"]["probe"]),
        probe_minus_control={
            name: compare(lambda c, n=name: c[n]["control"], lambda c, n=name: c[n]["probe"]) for name in SCHEDULES
        },
        by_rank=ranks,
    )


def verify(root):
    source = g526_verify.verify(root)
    specs, jobs = g526_verify._plans(root)
    require(
        source["status"] in ("G527_PASS", "G527_CANDIDATE", "G527_REVIEW")
        and "different_inputs" not in source["review_reasons"],
        "Expected matched G5.27 inputs",
    )
    profiles = {name: _profiles(root / name, specs[name], jobs[name]) for name in SCHEDULES}
    blocks = source["deployments"]
    cases = [_case(a, b, profiles) for a, b in zip(*(blocks[name]["cases"] for name in SCHEDULES))]
    by_owner = {}
    for owner in sorted({c["owner"] for c in cases}):
        rows = [c for c in cases if c["owner"] == owner]
        require(
            sorted(i for c in rows for i in c["single"]["layers"]) == list(range(LAYERS))
            and sum(c["probe_slot"] == "early1" for c in rows) == 3,
            "Incomplete sampled layer rotation",
        )
        by_owner[str(owner)] = _summary(rows)
    # Retain trajectory checks and per-arm evidence, never pool the two very different early repeats.
    return dict(
        status=source["status"].replace("G527_", "G530_"),
        trials=source["trials"],
        deployment_order=source["deployment_order"],
        review_reasons=source["review_reasons"],
        quality=source["quality"],
        paired=source["paired"],
        deployments={name: blocks[name]["cases"] for name in SCHEDULES},
        delta="chunked_minus_single",
        diagnostic=True,
        overall=_summary(cases),
        by_owner=by_owner,
        cases=cases,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    print(json.dumps(verify(parser.parse_args().root), separators=(",", ":"), allow_nan=False))
