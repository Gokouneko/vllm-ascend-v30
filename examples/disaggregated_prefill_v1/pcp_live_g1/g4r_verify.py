# SPDX-License-Identifier: Apache-2.0
"""Audit a G4R accuracy-only run or rebuild a full G4R run with its original AUTO choices."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import g3_verify
import g4_verify
from g1_verify import LAYERS, require
from g3_accuracy import check_vectors
from g4_metrics import calibrate, trace_summary
from g4_plan import R_STAGES, RECHECK, REPLAYS, SHAPES
from g4r_append import append_summary, check_append
from g4r_diagnosis import diagnose
from g4r_positions import position_review
from g34_verify import _observe as observe_mlp


def _check_execution(worker, summary, *, o_rows=None):
    data = worker["g4"]
    label = summary["g4_label"]
    require(worker["g4_candidate"] == summary["g4_candidate"], "Candidate changed within load")
    n, suffix = summary["background"], summary["suffix"]
    rows = o_rows if o_rows is not None else n + (suffix if label in ("B1", "OM", "OS") else suffix // 2)
    require(
        data["o_rows"] == [rows] * LAYERS and all(type(x) is int for x in data["o_rows"]),
        "o_proj execution does not match the selected candidate",
    )
    extra = ["o_rows"]
    accuracy_only = summary.get("accuracy_only", False)
    require(worker.get("accuracy_only", False) is accuracy_only, "Wrong worker accuracy mode")
    if accuracy_only:
        check_append(data["append_state"])
        extra.append("append_state")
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


def _diagnose(accuracy, trace, n):
    accuracy["replay"] = _replayed(trace, n)
    changes = accuracy["replay"]["changed"]
    accuracy["unstable_repeat"] = bool(changes["repeat_o"] or changes["repeat_mlp"])
    accuracy["diagnosis"] = diagnose(trace, n)
    accuracy["position_review"] = position_review(trace)


def _review_reasons(accuracy, append, total):
    detail = accuracy["diagnosis"]
    checks = {
        "decode_coverage": accuracy["aligned"] != total or bool(detail["missing_streams"]),
        "decode_difference": accuracy["aligned"] != accuracy["same_output_hidden_kv"]
        or accuracy["aligned"] != accuracy["same_all_stages"],
        "excluded_pair": bool(accuracy["pair_exclusions"]),
        "later_decode": any(p["excluded"] or p["first_later_hidden"] is not None for p in accuracy["focus"]),
        "operator_repeat": accuracy["unstable_repeat"],
        "repeat_coverage": any(
            detail[k]["missing_streams"] or detail[k]["later_unavailable"]
            for k in ("native_repeat", "candidate_repeat")
        ),
        "native_repeat": bool(detail["native_repeat"]["changed"]),
        "candidate_repeat": bool(detail["candidate_repeat"]["changed"]),
        "append_state": not append["complete_match"],
    }
    return [key for key, changed in checks.items() if changed]


class Audit(g4_verify.Audit):
    version = "G4R"

    def _observe_layers(self, turns, worker, summary):
        extra = _check_execution(worker, summary)
        return observe_mlp(turns, worker, summary, version="g4", stages=R_STAGES, extra_keys=extra)

    def _calibrate(self, trace, measured, n):
        accuracy, timing, evidence = calibrate(trace, measured, n, stages=R_STAGES)
        # New diagnostic fields never retroactively change an existing run's profile or routing.
        _diagnose(accuracy, trace, n)
        timing["position_review"] = position_review(measured)
        evidence.update(
            unsafe=evidence["unsafe"] or accuracy["unstable_repeat"], candidate=trace[0][0]["summary"]["g4_candidate"]
        )
        return accuracy, timing, evidence

    def _validate(self):
        if not self.accuracy_only:
            super()._validate()
            for row in self.cells:
                row["validation"]["position_review"] = position_review(self.by_phase[row["cell"], "validation"])
            return
        for cell, (suffix, n) in enumerate(SHAPES):
            trace = self.by_phase[cell, "trace"]
            require(len(trace) == self.sizes[cell]["trace"], "Missing precision pair")
            accuracy, _ = trace_summary(trace, R_STAGES)
            _diagnose(accuracy, trace, n)
            append = append_summary(trace)
            reasons = _review_reasons(accuracy, append, n * len(trace))
            self.cells.append(
                dict(
                    cell=cell,
                    suffix=suffix,
                    background=n,
                    candidate=RECHECK[suffix, n],
                    pairs=dict(trace=len(trace)),
                    trace=accuracy,
                    append=append,
                    review_reasons=reasons,
                    status="REVIEW" if reasons else "OK",
                )
            )

    def report(self):
        result = super().report()
        if self.accuracy_only:
            return result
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
