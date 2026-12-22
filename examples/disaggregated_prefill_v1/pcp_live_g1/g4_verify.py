# SPDX-License-Identifier: Apache-2.0
"""Audit a resident G4 run and recompute every AUTO decision using only its earlier calibration."""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import g3_verify
from g1_verify import require
from g2_verify import _read
from g4_metrics import COLUMNS, calibrate, validate
from g4_plan import PAIRS, SHAPES, TRACE_PAIRS, pair_counts
from g4_runtime import policy, ticket
from g22_plan import trial_dir
from g34_verify import _observe as observe_mlp


def _route(table, summary):
    return policy.decide(
        table, prefix=8192, suffix=summary["suffix"], decodes=summary["background"], block=128, ready=True
    )


def _check_route(folder, summary, worker, table):
    check_decision(folder, summary, worker, _route(table, summary))


def check_decision(folder, summary, worker, expected):
    entry = _read(folder / "entry.json")
    require(
        worker["decision"] == expected
        and entry["mode"] == worker["mode"] == expected["mode"]
        and ticket(entry) == ticket(worker)
        and entry["peers"] == worker["peers"]
        and entry["cell"] == summary["cell"]
        and entry["suffix"] == summary["suffix"],
        "AUTO decision or entry contradicts frozen calibration",
    )
    path = folder / "accepted.json"
    wait = worker.get("admission_wait_ms")
    if expected["mode"] == "C":
        require(
            _read(path) == ticket(worker)
            and type(wait) in (float, int)
            and math.isfinite(wait)
            and 0 <= wait <= summary["metrics"]["append_ttft_ms"],
            "Missing or inconsistent AUTO acknowledgement",
        )
    else:
        require(not path.exists() and wait is None, "Native AUTO request reserved a helper")
    summary.update(decision=expected, admission_wait_ms=wait)
    return entry


class Audit(g3_verify.Audit):
    version = "G4"

    def __init__(self, out):
        super().__init__(out)
        self.sizes = [pair_counts(self.version == "G4R", shape) for shape in SHAPES]
        require(self.config["bg_output"] == 128, "Wrong G4 output length")
        self.per_cell = 2
        self.observed = []
        self.by_phase = defaultdict(list)
        self.profile = None
        self.choices = []
        self.orders = 0
        self.accuracy_only = self.plan.get("accuracy_only", False)
        self.limit = next((t["index"] for t in self.sequence if t["phase"] == "validation"), None)
        require(
            self.accuracy_only is self.config.get("accuracy_only", False)
            and self.accuracy_only is (self.limit is None)
            and (not self.accuracy_only or self.version == "G4R" and all(t["phase"] == "trace" for t in self.sequence)),
            "Inconsistent G4 verification mode",
        )

    def _observe(self, turns, worker, summary):
        folder = trial_dir(self.root, summary)
        if summary["phase"] == "validation":
            require(self.profile is not None, "Missing calibration before validation")
            if summary["index"] == self.limit:
                require(_read(self.root / "profile.json") == self.profile, "Calibration differs from earlier trials")
        if summary["mode"] == "AUTO":
            _check_route(folder, summary, worker, self.profile["table"])
            self.choices.append(worker["mode"])
        else:
            require("decision" not in worker and not (folder / "accepted.json").exists(), "Unexpected AUTO evidence")
        summary["g4_label"] = summary.get("g4_candidate", "S") if worker["mode"] == "C" else "B1"
        item = self._observe_layers(turns, worker, summary)
        self.orders += int(bool(item["trace"]["order"]))
        self.observed.append(item)

    def _observe_layers(self, turns, worker, summary):
        return observe_mlp(turns, worker, summary, version="g4")

    def _calibrate(self, trace, measured, n):
        return calibrate(trace, measured, n)

    def _complete_cell(self):
        # Interleaved cells are adjacent pairs, with no reusable control across phases.
        a, b = self.observed
        if a["summary"]["mode"] != "B1":
            a, b = b, a
        s = a["summary"]
        require(s["mode"] == "B1" and b["summary"]["mode"] != "B1", "Expected one native control")
        self.by_phase[s["cell"], s["phase"]].append((a, b))
        self.records, self.changes, self.observed = [], [], []
        if len(self.arms) == self.limit:
            self._freeze()
        if len(self.arms) == len(self.sequence):
            self._validate()

    def _freeze(self):
        table = {}
        for cell, (suffix, n) in enumerate(SHAPES):
            trace, measured = (self.by_phase.pop((cell, p)) for p in ("trace", "calibration"))
            counts = self.sizes[cell]
            require(
                len(trace) == counts["trace"] and len(measured) == counts["calibration"], "Incomplete G4 calibration"
            )
            accuracy, timing, evidence = self._calibrate(trace, measured, n)
            table[f"8192/{suffix}/{n}"] = evidence
            choice = _route(table, measured[0][0]["summary"])
            self.cells.append(
                dict(
                    cell=cell,
                    suffix=suffix,
                    background=n,
                    trace=accuracy,
                    calibration=timing,
                    reason=choice["reason"],
                    mode=choice["mode"],
                    status="PENDING",
                )
            )
        self.profile = dict(
            nonce=self.plan["nonce"],
            model=self.plan["model"],
            prefix_sha256=self.resident["prefix_sha256"],
            trials=self.limit,
            table=table,
        )

    def _validate(self):
        require(len(self.choices) == sum(v["validation"] for v in self.sizes), "Incomplete AUTO coverage")
        for row in self.cells:
            pairs = self.by_phase[row["cell"], "validation"]
            counts = self.sizes[row["cell"]]
            require(len(pairs) == counts["validation"], "Missing validation pair")
            val = row["validation"] = validate(pairs)
            trace = row["trace"]
            complete = (
                trace["aligned"]
                == trace["same_all_stages"]
                == trace["same_output_hidden_kv"]
                == counts["trace"] * row["background"]
                and not trace.get("unstable_repeat")
                and not trace["pair_exclusions"]
                and all(p["first_later_hidden"] is None for p in trace["focus"])
                and not row["calibration"]["dropped"]
                and not val["dropped"]
                and val["outcome"] in ("native_control", "lower_in_both_orders")
            )
            row["status"] = "OK" if complete else "REVIEW"

    def report(self):
        result = super().report()
        result.pop("pairs_per_cell")
        if self.accuracy_only:
            return dict(result, accuracy_only=True, runner_order_trials=self.orders)
        result.update(
            pairs_per_shape=dict(trace=TRACE_PAIRS, calibration=PAIRS, validation=PAIRS),
            frozen_after_trials=self.limit if self.profile else None,
            runner_order_trials=self.orders,
            auto_modes=Counter(self.choices),
            auto_switches=sum(a != b for a, b in zip(self.choices, self.choices[1:])),
            metric_columns=COLUMNS,
        )
        return result

    def finish(self):
        result = super().finish()
        if self.accuracy_only:
            require(
                not (self.root / "profile.json").exists()
                and not self.choices
                and result["link"]["splits"] * 2 == len(self.sequence),
                "Expected only paired native and PCP accuracy controls",
            )
            if self.orders != len(self.sequence):
                result["status"] = f"{self.version}_REVIEW"
            return result
        require(result["link"]["splits"] == self.limit // 2 + self.choices.count("C"), "AUTO split count mismatch")
        if not result["auto_switches"] or self.orders != len(self.sequence):
            result["status"] = f"{self.version}_REVIEW"
        return result


def verify(out):
    return g3_verify.verify(out, audit_type=Audit)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    result = verify(parser.parse_args().run_dir)
    print(json.dumps(result, allow_nan=False, indent=2))
    raise SystemExit(0 if result["status"] == "G4_PASS" else 1)
