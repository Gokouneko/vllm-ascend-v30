# SPDX-License-Identifier: Apache-2.0
"""Reconstruct G4A from an existing result directory, including D and H projection evidence."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import g3_verify
from g1_verify import require
from g4_metrics import trace_summary
from g4_plan import R_STAGES, RECHECK, SHAPES
from g4a_compare import check_probe, compare_probes
from g4a_plan import GROUPS, arms
from g4r_append import append_summary
from g4r_verify import _check_execution, _diagnose, _review_reasons
from g22_plan import trial_dir
from g34_verify import _observe as observe_mlp


def _compare(pairs, n):
    accuracy, _ = trace_summary(pairs, R_STAGES)
    _diagnose(accuracy, pairs, n)
    append = append_summary(pairs)
    probes = compare_probes(pairs)
    reasons = _review_reasons(accuracy, append, n * len(pairs))
    if not probes["complete_match"]:
        reasons.append("append_projections")
    if not all(item["trace"]["order"] for pair in pairs for item in pair):
        reasons.append("missing_runner_order")
    return dict(
        status="REVIEW" if reasons else "OK",
        review_reasons=reasons,
        trace=accuracy,
        append=append,
        projections=probes,
    )


def _totals(cells):
    summary = {}
    for label in ("R", "Q", "F", "L"):
        rows = [c["comparisons"][label] for c in cells if label in c["comparisons"]]
        if not rows:
            continue
        summary[label] = dict(
            shapes=len(rows),
            pairs=sum(r["append"]["paired"]["comparisons"] for r in rows),
            append_aligned=sum(r["append"]["paired"]["aligned"] for r in rows),
            append_matched=sum(r["append"]["paired"]["matched"] for r in rows),
            decode_aligned=sum(r["trace"]["aligned"] for r in rows),
            decode_output_hidden_kv_matched=sum(r["trace"]["same_output_hidden_kv"] for r in rows),
            shapes_ok=sum(r["status"] == "OK" for r in rows),
        )
    return summary


class Audit(g3_verify.Audit):
    version = "G4A"
    variants = staticmethod(arms)

    def __init__(self, out):
        super().__init__(out)
        require(self.config.get("accuracy_only") is True and self.config["bg_output"] == 128, "Expected trace controls")
        self.per_cell = GROUPS * len(self.variants(SHAPES[0][0]))
        self.observed = []
        self.orders = 0

    def _receipt(self, record, side, summary):
        check_probe(record["projection_probe"], side, summary["append_arm"], summary["background"], summary["suffix"])
        return None, None

    def _metadata(self, suffix, n, comparisons):
        return dict(original=RECHECK[suffix, n])

    def _observe(self, turns, worker, summary):
        name = summary["append_arm"]
        side = "B1" if name == "B1" else "D"
        require(
            worker["append_arm"] == name
            and worker["mode"] == summary["mode"]
            and "decision" not in worker
            and not (trial_dir(self.root, summary) / "accepted.json").exists(),
            "Unexpected append arm or dynamic decision",
        )
        summary["g4_label"] = "B1" if side == "B1" else summary["g4_candidate"]
        o_rows, mlp_rows = self._receipt(worker, side, summary)
        extra = _check_execution(worker, summary, o_rows=o_rows)
        item = observe_mlp(turns, worker, summary, version="g4", stages=R_STAGES, extra_keys=extra, mlp_rows=mlp_rows)
        item["stages"] = dict(worker["projection_probe"]["stages"])
        self.orders += int(bool(item["trace"]["order"]))
        self.observed.append(item)

    def _complete_cell(self):
        index = len(self.cells)
        suffix, n = SHAPES[index]
        groups = [{} for _ in range(GROUPS)]
        require(len(self.observed) == self.per_cell, "Missing append trials")
        for item, arm in zip(self.observed, self.arms[-self.per_cell :]):
            s = item["summary"]
            label = s["append_arm"]
            helper = arm["helper"]
            require((helper is None) == (label == "B1"), "Unexpected helper participation")
            if helper is not None:
                self._receipt(helper, "H", s)
                item["stages"].update(helper["projection_probe"]["stages"])
            groups[s["pair"] - 1][label] = item
        names = self.variants(suffix)
        require(all(set(group) == set(names) for group in groups), "Incomplete reference group")
        comparisons = {label: _compare([(g["B1"], g[label]) for g in groups], n) for label in names if label != "B1"}
        metadata = self._metadata(suffix, n, comparisons)
        ok = all(c["status"] == "OK" for c in comparisons.values())
        self.cells.append(
            dict(
                cell=index,
                suffix=suffix,
                background=n,
                **metadata,
                comparisons=comparisons,
                status="OK" if ok else "REVIEW",
            )
        )
        self.records, self.changes, self.observed = [], [], []
        if len(self.cells) < len(SHAPES):
            self.per_cell = GROUPS * len(self.variants(SHAPES[len(self.cells)][0]))

    def report(self):
        result = super().report()
        result["groups_per_cell"] = result.pop("pairs_per_cell")
        return dict(result, accuracy_only=True, runner_order_trials=self.orders, by_arm=_totals(self.cells))

    def finish(self):
        result = super().finish()
        require(
            len(self.cells) == len(SHAPES)
            and result["link"]["splits"] == sum(t["mode"] == "C" for t in self.sequence)
            and not (self.root / "profile.json").exists(),
            "Unexpected append link or profile",
        )
        return result


def verify(out):
    return g3_verify.verify(out, audit_type=Audit)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    result = verify(parser.parse_args().run_dir)
    print(json.dumps(result, allow_nan=False, indent=2))
    raise SystemExit(0 if result["status"] == "G4A_PASS" else 1)
