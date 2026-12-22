# SPDX-License-Identifier: Apache-2.0
"""Audit a complete G4F sweep with unchanged primary assignments and separate matched timing."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import g3_verify
import g4c_verify
import g4f_metrics
import g4f_plan
from analyze_g4c import FIELDS, TPOT
from g1_verify import require
from g4e_verify import _counts
from g4f_plan import geometry, selected


class Audit(g4c_verify.Audit):
    version = "G4F"
    schedule = g4f_plan
    contrasts = g4f_metrics.CONTRASTS

    def __init__(self, out):
        super().__init__(out)
        self.per_cell = len(self.schedule.ARMS)

    def receipt(self, record, side, t):
        require(
            not {"scan_index", "search_index", "append_logits_sha256", "decision", "g4d", "g4e"}.intersection(record),
            "Unexpected G4F calibration, decision or accuracy evidence",
        )
        if side != "H":
            require(record["g4f"] is True and record["g4f_arm"] == t["g4f_arm"], "Wrong G4F timing arm")
        if side == "B1":
            return g4c_verify._receipt(record, side, t)
        n, suffix, arm = t["background"], t["suffix"], t["append_arm"]
        probe = dict(record["projection_probe"])
        if arm == "E":
            inner = probe.pop("mlp_probe")
            expected = selected(side, n, suffix)
            require(
                set(inner) == {"selected", "counts"}
                and inner["selected"] == expected
                and all(type(x) is int for layout in inner["selected"].values() for b in layout for x in b),
                "Wrong G4F MLP selection or extra replay",
            )
            _counts(inner, expected)
        rows = geometry(side, n, suffix, arm)
        return g4c_verify._check_rows(dict(record, projection_probe=probe), side, t, rows)

    def summarize(self, groups):
        return g4f_metrics.summarize(
            groups, arms=self.schedule.ARMS, pairs=self.schedule.PAIRS, contrasts=self.contrasts
        )

    def _complete_cell(self):
        # Interleaved groups. Consume all adjacent trials before starting the next load.
        t = self.records[0]
        i, pair = t["cell"], t["pair"]
        require(
            tuple(s["g4f_arm"] for s in self.records) == self.schedule.order(i, pair)
            and all((s["cell"], s["pair"]) == (i, pair) for s in self.records),
            "G4F order or pairing changed",
        )
        group = {}
        for item, run in zip(self.observed, self.arms[-self.per_cell :]):
            trial, helper = item["summary"], run["helper"]
            require((helper is None) == (trial["mode"] == "B1"), "Unexpected helper participation")
            if helper is not None:
                self.receipt(helper, "H", trial)
            item["measurement"] = g4f_metrics.measure(item, run["worker"])
            group[trial["g4f_arm"]] = item
        require(len(self.groups[i]) == pair, "Missing G4F group")
        self.groups[i][pair] = group
        self.counts[t["phase"]] += 1
        if pair == self.schedule.PAIRS:
            groups = self.groups.pop(i)
            result = self.summarize([groups[j] for j in range(pair + 1)])
            self.cells.append(dict(cell=i, suffix=t["suffix"], background=t["background"], **result))
            self.cells.sort(key=lambda c: c["cell"])
        self.records, self.changes, self.observed = [], [], []

    def report(self):
        result = g3_verify.Audit.report(self)
        return dict(
            result,
            seed=self.config["seed"],
            groups=dict(self.counts),
            frozen_rows=self.plan["frozen_rows"],
            e_layouts=self.plan["e_layouts"],
            totals=g4f_metrics.totals(self.cells, contrasts=self.contrasts),
        )

    def finish(self):
        require(
            not self.groups
            and not (self.root / "profile.json").exists()
            and len(self.cells) == len(self.schedule.SHAPES)
            and not (self.root / "g4d-values").exists(),
            "Incomplete G4F or unexpected online profiling",
        )
        report = g3_verify.Audit.finish(self)
        require(report["link"]["splits"] == self.expected_splits(), "Wrong frozen split count")
        return report

    def expected_splits(self):
        return sum(t["mode"] == "C" for t in self.sequence)


def verify(out):
    return g3_verify.verify(out, audit_type=Audit)


def _vector(row, fields=FIELDS):
    return None if row is None else [round(row[k], 6) if row[k] is not None else None for k in fields]


def _stats(row):
    return dict(
        pairs=row["pairs"],
        order_counts=row["order_counts"],
        input_order_balanced_ms=_vector(row["input_order_balanced_ms"]),
        order_balanced_ms=_vector(row["order_balanced_ms"]),
        median_ms=_vector(row["median_ms"], g4f_metrics.MAIN),
        lower=[row["lower"][k] for k in g4f_metrics.MAIN],
        median_abs_tpot_ms=row["median_abs_ms"][TPOT],
        tpot_by_input_ms={k: v[TPOT] if v else None for k, v in row["by_input_ms"].items()},
        tpot_by_first_ms={k: v[TPOT] if v else None for k, v in row["by_first_ms"].items()},
        leave_one_out_tpot_ms=row["leave_one_out_range_ms"][TPOT],
        unestimable_deletions=row["unestimable_deletions"],
    )


def _contrast(row):
    result = dict(
        all=_stats(row["all"]),
        dropped=row["dropped"],
        matched=_stats(row["matched"]) if row["dropped"] else "same_as_all",
    )
    result["exclusions"] = [
        {k: r[k] for k in ("pair", "input", "trials", "excluded", "events")}
        for r in (row["warmup"], *row["rows"])
        if r["excluded"]
    ]
    return result


def _samples(measurements):
    # Keep individual absolute timings for future comparisons without shipping prompts or fingerprints.
    samples = []
    for group in measurements:
        if not group["pair"]:
            continue
        for label, run in group["arms"].items():
            waits = run.get("waits")
            endpoints = [round(waits[k]["total_ms"], 6) if waits else None for k in ("d", "h")]
            samples.append(
                [
                    run["index"],
                    group["pair"],
                    group["input"],
                    label,
                    *_vector(run["metrics"], SAMPLE_METRICS),
                    *endpoints,
                ]
            )
    return sorted(samples)


SAMPLE_METRICS = (*FIELDS, "bg_tpot_p95_ms", "covering_gap_ms", "arrival_during_mix")


def compact(report):
    columns = ["trial", "pair", "input", "arm", *SAMPLE_METRICS, "d_exchange_ms", "h_exchange_ms"]
    result = dict(
        report, cells=[], balanced_fields=list(FIELDS), main_fields=list(g4f_metrics.MAIN), sample_fields=columns
    )
    if "link" in result:
        result["link"] = {key: report["link"][key] for key in ("calls", "splits", "prefix_transfers")}
    for cell in report.get("cells", []):
        contrasts = {k: _contrast(v) for k, v in cell["contrasts"].items()}
        row = {k: cell[k] for k in ("cell", "suffix", "background", "status")}
        result["cells"].append(dict(row, contrasts=contrasts, samples=_samples(cell["measurements"])))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--compact", action="store_true")
    args = parser.parse_args()
    result = verify(args.run_dir)
    print(json.dumps(compact(result) if args.compact else result, allow_nan=False, separators=(",", ":")))
    raise SystemExit(0 if result["status"] == "G4F_PASS" else 1)
