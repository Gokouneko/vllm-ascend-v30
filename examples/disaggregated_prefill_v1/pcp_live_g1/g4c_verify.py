# SPDX-License-Identifier: Apache-2.0
"""Audit the two fresh G4C inputs separately, then report matched timing pairs only."""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import g3_verify
from g1_verify import LAYERS, require
from g4_metrics import COLUMNS
from g4_plan import R_STAGES, SHAPES
from g4a_compare import check_receipt
from g4a_verify import _compare
from g4b_plan import OPS
from g4b_summary import _comparison
from g4c_metrics import timing
from g4c_plan import PAIRS, STREAMS, geometry
from g4r_verify import _check_execution
from g22_plan import trial_dir
from g34_verify import _eligibility
from g34_verify import _observe as observe_mlp


def _receipt(record, side, t):
    trace = t["phase"] == "trace"
    n, suffix = t["background"], t["suffix"]
    require("search_index" not in record and "decision" not in record, "Unexpected online selection")
    if side == "B1":
        require("row_plan" not in record, "B1 cannot use a split layout")
        if trace:
            check_receipt(record["projection_probe"], "B1", "B1", {})
        else:
            require("projection_probe" not in record, "Instrumented B1 timing trial")
        return None, None
    arm = t["append_arm"]
    if arm == "L":
        rows = geometry(side, n, suffix)
    else:
        import g4d_plan

        rows = g4d_plan.geometry(side, n, suffix, arm)
    return _check_rows(record, side, t, rows)


def _check_rows(record, side, t, rows):
    arm, n, suffix = t["append_arm"], t["background"], t["suffix"]
    trace = t["phase"] == "trace"
    if side == "D":
        require(
            record["row_plan"] == rows and all(type(x) is int for pair in record["row_plan"].values() for x in pair),
            "Wrong frozen D geometry",
        )
    local = suffix // 2 + (n if side == "D" else 0)
    expected = {op: [*rows[op], local, LAYERS] for op in (OPS if side == "H" else ("qkv",))}
    check_receipt(record["projection_probe"], side, arm, expected, capture=trace)
    return rows["o"][0], rows["mlp"][0]


def _trace_result(pairs, n):
    require(len(pairs) == 2, "Expected two trace pairs for each input")
    result = _compare(pairs, n)
    trace = result["trace"]
    diagnosis = trace["diagnosis"]
    # Do not let incomplete coverage masquerade as a numerical change. Preserve all exclusions.
    controls = ("paired", "native_repeat", "candidate_repeat", "other_pair_controls")
    if any(diagnosis[k]["changed"] for k in controls):
        result["review_reasons"].append("aligned_difference")
    if any(p["reason"] in ("background_changed", "target_changed") for p in trace["pair_exclusions"]):
        result["review_reasons"].append("output_difference")
    if result["review_reasons"]:
        result["status"] = "REVIEW"
    return result


def _cell(index, groups):
    suffix, n = SHAPES[index]
    require(len(groups["warmup"]) == 1 and len(groups["timing"]) == PAIRS, "Incomplete timing plan")
    checks = {}
    for stream in STREAMS:
        pairs = [pair for pair in groups["trace"] if pair[0]["summary"]["g4c_stream"] == stream]
        checks[str(stream)] = _trace_result(pairs, n)
    measured = timing(groups["timing"])
    warmup = _eligibility(*groups["warmup"][0])
    reasons = []
    if any(c["status"] != "OK" for c in checks.values()):
        reasons.append("trace_review")
    if warmup in ("target_changed", "background_changed") or measured["unsafe"]:
        reasons.append("output_difference")
    if measured["outcome"] != "lower_in_both_orders":
        reasons.append(measured["outcome"])
    return dict(
        cell=index,
        suffix=suffix,
        background=n,
        inputs=checks,
        warmup_exclusion=warmup,
        timing=measured,
        review_reasons=reasons,
        status="REVIEW" if reasons else "OK",
    )


def _totals(cells):
    checks = [v for cell in cells for v in cell["inputs"].values()]
    return dict(
        append_pairs=sum(v["append"]["paired"]["comparisons"] for v in checks),
        append_matched=sum(v["append"]["paired"]["matched"] for v in checks),
        decode_planned=sum(v["trace"]["diagnosis"]["paired"]["comparisons"] for v in checks),
        decode_aligned=sum(v["trace"]["aligned"] for v in checks),
        decode_matched=sum(v["trace"]["same_output_hidden_kv"] for v in checks),
        timed_valid=sum(len(cell["timing"]["valid"]) for cell in cells),
        timed_dropped=sum(len(cell["timing"]["dropped"]) for cell in cells),
        timing_outcomes=Counter(cell["timing"]["outcome"] for cell in cells),
        fully_checked_wins=[[c["suffix"], c["background"]] for c in cells if c["status"] == "OK"],
    )


class Audit(g3_verify.Audit):
    version = "G4C"
    receipt = staticmethod(_receipt)

    def __init__(self, out):
        super().__init__(out)
        require(
            self.config["bg_output"] == 128 and self.config["experiment"] == self.version,
            "Wrong frozen sweep configuration",
        )
        self.per_cell = 2
        self.observed = []
        self.groups = defaultdict(lambda: defaultdict(list))
        self.counts = Counter()

    def _observe(self, turns, worker, summary):
        arm = summary["append_arm"]
        require(
            worker["mode"] == summary["mode"]
            and worker["append_arm"] == arm
            and worker["accuracy_only"] is summary["accuracy_only"]
            and not (trial_dir(self.root, summary) / "accepted.json").exists(),
            "Unexpected G4C route or instrumentation",
        )
        self._observe_execution(turns, worker, summary)

    def _observe_execution(self, turns, worker, summary):
        arm = summary["append_arm"]
        summary["g4_label"] = "B1" if arm == "B1" else summary["g4_candidate"]
        o_rows, mlp_rows = self.receipt(worker, "B1" if arm == "B1" else "D", summary)
        extra = _check_execution(worker, summary, o_rows=o_rows)
        item = observe_mlp(turns, worker, summary, version="g4", stages=R_STAGES, extra_keys=extra, mlp_rows=mlp_rows)
        require(item["trace"]["order"], "Cannot compare G4C without the true runner order")
        if summary["phase"] == "trace":
            item["stages"] = dict(worker["projection_probe"]["stages"])
        self.observed.append(item)

    def _complete_cell(self):
        # Interleaved schedule. Only the two adjacent trials form a pair.
        for item, arm in zip(self.observed, self.arms[-2:]):
            summary = item["summary"]
            helper = arm["helper"]
            require((helper is None) == (summary["append_arm"] == "B1"), "Wrong G4C helper participation")
            if helper is not None:
                self.receipt(helper, "H", summary)
                if summary["phase"] == "trace":
                    item["stages"].update(helper["projection_probe"]["stages"])
        a, b = self.observed
        if a["summary"]["mode"] != "B1":
            a, b = b, a
        t = a["summary"]
        index, phase = t["cell"], t["phase"]
        self.groups[index][phase].append((a, b))
        self.counts[phase] += 1
        if phase == "trace" and t["pair"] == 4:
            self.cells.append(_cell(index, self.groups.pop(index)))
            self.cells.sort(key=lambda c: c["cell"])
        self.records, self.changes, self.observed = [], [], []

    def report(self):
        result = super().report()
        result.pop("pairs_per_cell")
        return dict(
            result,
            seed=self.config["seed"],
            frozen_rows=self.plan["frozen_rows"],
            pairs=dict(self.counts),
            metric_columns=COLUMNS,
            totals=_totals(self.cells),
        )

    def finish(self):
        result = super().finish()
        require(
            not self.groups
            and len(self.cells) == len(SHAPES)
            and result["link"]["splits"] * 2 == len(self.sequence)
            and not (self.root / "profile.json").exists(),
            "Unexpected G4C completion or online profile",
        )
        return result


def verify(out):
    return g3_verify.verify(out, audit_type=Audit)


def compact(report):
    """Retain per-input accuracy and timing details while omitting raw traces."""
    result = dict(report)
    result["cells"] = []
    for cell in report.get("cells", []):
        checks = {k: _comparison(v) for k, v in cell["inputs"].items()}
        result["cells"].append(dict(cell, inputs=checks))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--compact", action="store_true")
    args = parser.parse_args()
    result = verify(args.run_dir)
    if args.compact:
        print(json.dumps(compact(result), allow_nan=False, separators=(",", ":")))
    else:
        print(json.dumps(result, allow_nan=False, indent=2))
    raise SystemExit(0 if result["status"] == "G4C_PASS" else 1)
