# SPDX-License-Identifier: Apache-2.0
"""Audit actual runner positions and paired outputs in the G4I repeat of G4H input 2."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from itertools import combinations
from pathlib import Path

import g3_verify
import g4g_events
import g4h_verify
import g4i_plan
from g1_verify import require
from g2_audit import compare_rows
from review_g4h import _context, _first, _snapshot

FOCUS = 2
POSITION = 34


def _pair(left, right):
    ctx = _context(left, right)
    p, q = (item["positions"][FOCUS] for item in (left, right))
    first = _first(left["outputs"][FOCUS], right["outputs"][FOCUS])
    return dict(
        first_output=first,
        both_at_34=p == q == POSITION,
        same_slot=left["slots"][FOCUS] == right["slots"][FOCUS],
        same_focus_input=p == q and (first is None or first >= p),
        same_batch=ctx["same_mixed_inputs_and_order"],
        changed_history=ctx["changed_history"],
        shifted_positions=ctx["shifted_positions"],
        shifted_slots=ctx["shifted_slots"],
    )


def _group(group):
    rows = {k: _snapshot(group[k]) for k in g4i_plan.ARMS}
    arms = {}
    for k, row in rows.items():
        require(row["mode"] == ("C" if k == "E" else "B1"), "Unexpected G4I physical path")
        arms[k] = dict(
            trial=row["trial"], position=row["positions"][FOCUS], slot=row["slots"][FOCUS], before=row["before"][FOCUS]
        )
    comparisons = {f"{a}_vs_{b}": _pair(rows[a], rows[b]) for a, b in combinations(g4i_plan.ARMS, 2)}
    targets = []
    for label in ("R", "E"):
        diff = compare_rows(group["B1"]["turns"], group[label]["turns"])["mismatches"]
        targets.extend(
            dict(arm=label, turn=r["turn"], field=r["field"], first=r["position"]) for r in diff if r["turn"] != "bg"
        )
    return dict(pair=rows["B1"]["pair"], arms=arms, comparisons=comparisons, target_changes=targets)


def summarize(groups):
    require(len(groups) == g4i_plan.PAIRS + 1, "Incomplete G4I schedule")
    events = g4g_events.compare(groups)
    warmup, *rows = [_group(group) for group in groups]
    coverage = {}
    for arm in g4i_plan.ARMS:
        positions = Counter(r["arms"][arm]["position"] for r in rows)
        coverage[arm] = dict(at_34=positions[POSITION], positions={str(k): v for k, v in positions.items()})
    at_target = [r["pair"] for r in rows if all(item["position"] == POSITION for item in r["arms"].values())]
    aligned = [
        r["pair"] for r in rows if r["pair"] in at_target and all(p["same_batch"] for p in r["comparisons"].values())
    ]
    changes = any(events[k]["changed"] for k in ("B1_vs_R", "B1_vs_E", "R_vs_E"))
    targets = any(r["target_changes"] for r in [warmup, *rows])
    return dict(
        status="REVIEW" if changes or targets or not aligned else "OK",
        coverage=coverage,
        all_at_34=at_target,
        same_batch_at_34=aligned,
        events=events,
        rows=rows,
        warmup=warmup,
    )


class Audit(g4h_verify.Audit):
    version = "G4I"
    schedule = g4i_plan
    summarize = staticmethod(summarize)

    def report(self):
        # One fixed input. Do not apply the two-input performance estimator.
        report = g3_verify.Audit.report(self)
        report.update(seed=self.config["seed"], groups=dict(self.counts), focus=FOCUS, target_position=POSITION)
        return report


def verify(out):
    return g3_verify.verify(out, audit_type=Audit)


def compact(report):
    if report["status"] == "G4I_FAIL":
        return dict(status="G4I_FAIL", stage=report.get("stage"), errors=list(report.get("errors", {})))
    return dict(report, link={k: report["link"][k] for k in ("calls", "splits", "prefix_transfers")})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    result = compact(verify(parser.parse_args().run_dir))
    print(json.dumps(result, allow_nan=False, separators=(",", ":")))
    raise SystemExit(0 if result["status"] == "G4I_PASS" else 1)
