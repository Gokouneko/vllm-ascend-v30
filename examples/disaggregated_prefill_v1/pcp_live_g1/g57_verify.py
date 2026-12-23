# SPDX-License-Identifier: Apache-2.0
"""Verify G5.7 controls and retain matches per suffix as well as the cross-length intersection."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import g5_verify
from g1_verify import require
from g2_verify import _read
from g5_plan import trial_dir, trials
from g51_steps import candidates as decode_slots
from g56_plan import LAYERS
from g56_verify import PAIRS, _checked_delta
from g57_plan import PROJECTIONS, SHIFT, candidates

SHAPES = {"out": (2048, 2048), "gate": (2048, 12288)}
CATEGORIES = ("native_only", "triton_only", "both", "neither")


def _check_reference(projection, rows, n, width):
    groups = projection["equal_split_groups"]
    require(
        groups and all(groups) and sorted(k for group in groups for k in group) == sorted(projection["comparisons"]),
        "Invalid G5.7 equality groups",
    )
    for group in groups:
        comparisons = projection["comparisons"]
        require(
            all(comparisons[k]["native_vs_split"] == comparisons[group[0]]["native_vs_split"] for k in group),
            "Inconsistent G5.7 equality groups",
        )
    rotations = projection["full_vs_unshifted"]
    require(set(rotations) == {"original", "triton"}, "Missing row rotation")
    for result in rotations.values():
        _checked_delta(result, n, width)
    ref = projection["reference"]
    different = projection["comparisons"]["triton"]["native_vs_full"]["different"]
    require(
        set(ref) == {"different", "checked", *CATEGORIES}
        and all(type(x) is int and x >= 0 for x in ref.values())
        and ref["different"] == different
        and ref["checked"] == min(32768, different)
        and sum(ref[k] for k in CATEGORIES) == ref["checked"],
        "Bad G5.7 reference count",
    )
    bins = projection["native_vs_triton_bins"]
    require(
        len(bins) == (rows + 255) // 256
        and all(len(row) == (n + 511) // 512 for row in bins)
        and all(
            type(value) is int and 0 <= value <= min(256, rows - i * 256) * min(512, n - j * 512)
            for i, row in enumerate(bins)
            for j, value in enumerate(row)
        )
        and sum(map(sum, bins)) == different,
        "Bad G5.7 spatial counts",
    )


def _case(root, spec, trial):
    record, turns = g5_verify.verify_trial(root, spec, trial)
    worker = _read(trial_dir(root, trial) / "worker.json")
    data = worker["g57"]
    width, rows = trial["replay_width"], trial["suffix"] + 8
    require(
        record["width"] == 1
        and record["mode"] == "B1"
        and data["rows"] == rows
        and data["replay_width"] == width
        and data["shift"] == SHIFT
        and [layer["layer"] for layer in data["layers"]] == list(LAYERS),
        "Wrong G5.7 geometry or layers",
    )
    choices = {key: candidates(key, not spec["no_split_k"]) for key in PROJECTIONS}
    complete = {key: set(arms) for key, arms in choices.items()}
    split = {key: set(arms) for key, arms in choices.items()}
    control = True
    for layer in data["layers"]:
        projections = layer["projections"]
        require(set(projections) == set(PROJECTIONS), "Incomplete G5.7 projections")
        for key, p in projections.items():
            require(
                (p["k"], p["n"]) == SHAPES[key] and set(p["comparisons"]) == set(choices[key]),
                "Wrong G5.7 projection dimensions or candidates",
            )
            for name, pairs in p["comparisons"].items():
                require(set(pairs) == set(PAIRS), "Missing G5.7 comparison")
                exact = {k: _checked_delta(v, p["n"], width) for k, v in pairs.items()}
                if name == "original" and not exact["native_vs_full"]:
                    control = False
                if not all(exact.values()):
                    complete[key].discard(name)
                if not exact["native_vs_split"] or not exact["split_vs_repeat"]:
                    split[key].discard(name)
            _check_reference(p, rows, p["n"], width)
    focus = decode_slots(worker, turns, trial["stream"]) if trial["stream"] is not None else []
    return dict(
        source=trial["source"],
        owner=trial["owner"],
        suffix=trial["suffix"],
        seed=trial["seed"],
        replay_width=width,
        focus=focus,
        native_replay_exact=control,
        matching_operators={key: sorted(complete[key]) for key in choices},
        split_matches_native={key: sorted(split[key]) for key in choices},
        layers=data["layers"],
    )


def verify(root):
    spec = _read(root / "plan.json")
    require(spec.get("g57") is True, "Expected a G5.7 archive")
    cases = [_case(root, spec, trial) for trial in trials(spec)]
    controls = all(case["native_replay_exact"] for case in cases)
    common = {key: sorted(set.intersection(*(set(c["matching_operators"][key]) for c in cases))) for key in PROJECTIONS}
    return dict(
        status="G57_PASS" if controls and all(common.values()) else "G57_REVIEW",
        trials=len(cases),
        pcp_trials=0,
        shift=SHIFT,
        native_replay_exact=controls,
        matching_operators=common,
        cases=cases,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    report = verify(parser.parse_args().root)
    print(json.dumps(report, indent=2, allow_nan=False))
    raise SystemExit(0 if report["status"] == "G57_PASS" else 1)
