# SPDX-License-Identifier: Apache-2.0
"""Rebuild G4R evidence from a completed run, including all native replays and held-out AUTO choices."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import g3_verify
import g4_verify
from g1_verify import LAYERS, require
from g3_accuracy import check_vectors
from g4_metrics import calibrate
from g4_plan import R_STAGES, RECHECK, REPLAYS
from g34_verify import _observe as observe_mlp


def _check_execution(worker, summary):
    data = worker["g4"]
    label = summary["g4_label"]
    require(worker["g4_candidate"] == summary["g4_candidate"], "Candidate changed within load")
    n, suffix = summary["background"], summary["suffix"]
    rows = n + (suffix if label in ("B1", "OM", "OS") else suffix // 2)
    require(
        data["o_rows"] == [rows] * LAYERS and all(type(x) is int for x in data["o_rows"]),
        "o_proj execution does not match the selected candidate",
    )
    extra = ["o_rows"]
    if label == "B1" and summary["phase"] == "trace":
        extra.append("replay")
        replay = data["replay"]
        require(set(replay) == set(REPLAYS) and all(len(v) == LAYERS for v in replay.values()), "Incomplete G4R replay")
        check_vectors(data, n, (*R_STAGES, "history", "written"), [v for layers in replay.values() for v in layers])
    return extra


def _replayed(trace, n):
    # Only compare alternative shapes against the live B1 output on the same input.
    # Each observation counts one physical decode row in one layer of one native trace.
    counts = {name: 0 for name in REPLAYS}
    for native, _ in trace:
        record = native["trace"]
        for name, key in REPLAYS.items():
            for layer, probe in zip(record["layers"], record["replay"][name]):
                counts[name] += sum(a != b for a, b in zip(layer[key], probe))
    return dict(observations=len(trace) * LAYERS * n, changed=counts)


class Audit(g4_verify.Audit):
    version = "G4R"

    def _observe_layers(self, turns, worker, summary):
        extra = _check_execution(worker, summary)
        return observe_mlp(turns, worker, summary, version="g4", stages=R_STAGES, extra_keys=extra)

    def _calibrate(self, trace, measured, n):
        accuracy, timing, evidence = calibrate(trace, measured, n, stages=R_STAGES)
        accuracy["replay"] = _replayed(trace, n)
        changes = accuracy["replay"]["changed"]
        unstable = bool(changes["repeat_o"] or changes["repeat_mlp"])
        accuracy["unstable_repeat"] = unstable
        evidence.update(unsafe=evidence["unsafe"] or unstable, candidate=trace[0][0]["summary"]["g4_candidate"])
        return accuracy, timing, evidence

    def report(self):
        result = super().report()
        result.pop("pairs_per_shape")
        result["cells"] = [
            dict(row, candidate=RECHECK[row["suffix"], row["background"]], pairs=self.sizes[row["cell"]])
            for row in result["cells"]
        ]
        return result


def verify(out):
    return g3_verify.verify(out, audit_type=Audit)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    result = verify(parser.parse_args().run_dir)
    print(json.dumps(result, allow_nan=False, indent=2))
    raise SystemExit(0 if result["status"] == "G4R_PASS" else 1)
