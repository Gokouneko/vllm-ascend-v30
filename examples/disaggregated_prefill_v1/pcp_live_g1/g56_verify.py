# SPDX-License-Identifier: Apache-2.0
"""Check local projections on identical native inputs, keeping layer and sample controls separate."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import g5_verify
from g1_verify import require
from g2_verify import _read
from g5_plan import trial_dir, trials
from g51_steps import candidates as decode_slots
from g56_plan import LAYERS, PROJECTIONS, candidates

PAIRS = ("native_vs_full", "native_vs_split", "full_vs_split", "split_vs_repeat")


def _checked_delta(row, n, width):
    require(set(row) == {"different", "numeric", "max_abs", "decode", "shards"}, "Malformed G5.6 comparison")
    decode, shards = row["decode"], row["shards"]
    different, numeric, peak = row["different"], row["numeric"], row["max_abs"]
    require(
        type(different) is int
        and type(numeric) is int
        and len(decode) == 8
        and len(shards) == width
        and all(type(x) is int and 0 <= x <= n for x in decode)
        and all(type(x) is int and 0 <= x <= n * 1024 for x in shards)
        and 0 <= numeric <= different == sum(decode) + sum(shards)
        and math.isfinite(peak)
        and peak >= 0
        and (peak == 0) == (numeric == 0),
        "Inconsistent G5.6 difference counts",
    )
    return different == 0


def verify(root):
    spec = _read(root / "plan.json")
    require(spec.get("g56") is True, "Expected a G5.6 archive")
    sequence, options = trials(spec), candidates(spec)
    common = {key: set(options) for key in PROJECTIONS}
    cases, dimensions = [], {}
    controls = True
    for trial in sequence:
        record, turns = g5_verify.verify_trial(root, spec, trial)
        worker = _read(trial_dir(root, trial) / "worker.json")
        data = worker["g56"]
        width = trial["replay_width"]
        require(
            record["width"] == 1
            and record["mode"] == "B1"
            and data["rows"] == trial["suffix"] + 8
            and data["replay_width"] == width
            and [layer["layer"] for layer in data["layers"]] == list(LAYERS),
            "Wrong G5.6 native run, layer or replay geometry",
        )
        outputs = []
        for layer in data["layers"]:
            projections = layer["projections"]
            require(set(projections) == set(PROJECTIONS), "Missing G5.6 projection")
            for key, projection in projections.items():
                k, n = projection["k"], projection["n"]
                require(
                    set(projection) == {"k", "n", "comparisons"}
                    and type(k) is int
                    and k > 0
                    and type(n) is int
                    and n > 0
                    and dimensions.setdefault(key, (k, n)) == (k, n),
                    "Inconsistent G5.6 projection shape",
                )
                arms = projection["comparisons"]
                require(set(arms) == set(options), "Missing G5.6 operator")
                for arm, pairs in arms.items():
                    require(set(pairs) == set(PAIRS), "Missing G5.6 comparison")
                    exact = {name: _checked_delta(row, n, width) for name, row in pairs.items()}
                    if arm == "original" and not exact["native_vs_full"]:
                        controls = False
                    if not all(exact.values()):
                        common[key].discard(arm)
            outputs.append(dict(layer=layer["layer"], projections=projections))
        focus = decode_slots(worker, turns, trial["stream"]) if trial["stream"] is not None else []
        cases.append(
            dict(
                source=trial["source"],
                owner=trial["owner"],
                suffix=trial["suffix"],
                seed=trial["seed"],
                replay_width=width,
                focus=focus,
                layers=outputs,
            )
        )
    return dict(
        status="G56_PASS" if controls and all(common.values()) else "G56_REVIEW",
        trials=len(sequence),
        pcp_trials=0,
        native_replay_exact=controls,
        matching_operators={key: [name for name in options if name in eligible] for key, eligible in common.items()},
        cases=cases,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    report = verify(parser.parse_args().root)
    print(json.dumps(report, indent=2, allow_nan=False))
    raise SystemExit(0 if report["status"] == "G56_PASS" else 1)
