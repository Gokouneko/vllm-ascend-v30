# SPDX-License-Identifier: Apache-2.0
"""Audit matched G4D controls and reconstruct numerical differences from real cache writes."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import g3_verify
import g4c_verify
from g1_verify import require
from g4b_summary import _comparison
from g4c_plan import STREAMS
from g4d_plan import ARMS, SHAPES
from g4r_diagnosis import _contrast

SPLITS = tuple(k for k in ARMS if k != "B1")


def _worker_ids(groups):
    return [{arm: item["summary"]["index"] for arm, item in group.items()} for group in groups]


def _cell_input(groups, n, splits, contrasts):
    checks = {arm: g4c_verify._trace_result([(g["B1"], g[arm]) for g in groups], n) for arm in splits}
    # These observations reuse the same trials. Never add them to the number of B1 pairs.
    direct = {}
    for left, right in contrasts:
        pairs = {i: (g[left], g[right]) for i, g in enumerate(groups)}
        direct[f"{left}_vs_{right}"] = _contrast(pairs, n)[0]
    return dict(trials=_worker_ids(groups), comparisons=checks, direct_decode=direct)


def _numbers(store, workers, data):
    # Read binary data after the final reuse and HCCL teardown, never during the requests.
    from g4d_numeric import compare

    groups = [{k: workers[v] for k, v in ids.items()} for ids in data["trials"]]
    for arm, result in data["comparisons"].items():
        first, second = groups
        reasons = result["review_reasons"]
        for label in ("B1", arm):
            if first[label]["append_logits_sha256"] != second[label]["append_logits_sha256"]:
                reasons.append(f"{label}_logits_repeat")
        results = [compare(store, g["B1"], g[arm]) for g in groups]
        if any(m["logits"]["different_values"] for m in results):
            reasons.append("append_logits")
        result["numbers"] = results
        if reasons:
            result["status"] = "REVIEW"


def _totals(cells, splits=SPLITS):
    totals = {}
    for arm in splits:
        records = [v["comparisons"][arm] for c in cells for v in c["inputs"].values()]
        paired = [r["trace"]["diagnosis"]["paired"] for r in records]
        numeric = [item for r in records for item in r["numbers"]]
        totals[arm] = dict(
            comparisons=len(numeric),
            append_state_and_output_matched=sum(r["append"]["paired"]["matched"] for r in records),
            append_output_changed=sum(
                sum(d.get("first_output") is not None for d in r["append"]["paired"]["differences"]) for r in records
            ),
            logits_changed=sum(bool(m["logits"]["different_values"]) for m in numeric),
            top1_changed=sum(not m["logits"]["top1_match"] for m in numeric),
            d_kv_changed=sum(bool(m["d_kv_changed"]) for m in numeric),
            h_kv_changed=sum(bool(m["h_kv_changed"]) for m in numeric),
            decode={
                key: sum(r[key] for r in paired)
                for key in (
                    "comparisons",
                    "aligned",
                    "changed",
                    "state_changed",
                    "output_changed",
                    "later_changed",
                    "later_unavailable",
                )
            },
        )
    return totals


class Audit(g4c_verify.Audit):
    version = "G4D"
    variants = ARMS
    contrasts = (("L", "H0"), ("H0", "U"))

    def __init__(self, out):
        super().__init__(out)
        require(self.config.get("accuracy_only") is True, "Expected accuracy-only experiment")
        self.splits = tuple(k for k in self.variants if k != "B1")
        self.per_cell = self.plan["pairs"] * len(self.variants)

    def _observe(self, turns, worker, summary):
        require(
            worker.get(self.version.lower()) is True and worker.get("append_logits_sha256"),
            "Missing numerical evidence",
        )
        super()._observe(turns, worker, summary)

    def _complete_cell(self):
        index = len(self.cells)
        suffix, n = SHAPES[index]
        groups = {stream: [{}, {}] for stream in STREAMS}
        require(len(self.observed) == self.per_cell, "Incomplete G4D cell")
        for item, run in zip(self.observed, self.arms[-self.per_cell :]):
            t = item["summary"]
            arm = t["append_arm"]
            helper = run["helper"]
            require((helper is None) == (arm == "B1"), "Wrong G4D helper participation")
            if helper is not None:
                self.receipt(helper, "H", t)
                item["stages"].update(helper["projection_probe"]["stages"])
            groups[t["g4c_stream"]][(t["pair"] - 1) // len(STREAMS)][arm] = item
        require(all(set(g) == set(self.variants) for rows in groups.values() for g in rows), "Incomplete G4D controls")
        inputs = {str(k): _cell_input(rows, n, self.splits, self.contrasts) for k, rows in groups.items()}
        self.cells.append(dict(cell=index, suffix=suffix, background=n, inputs=inputs, status="PENDING_NUMERIC"))
        self.records, self.changes, self.observed = [], [], []

    def report(self):
        result = g3_verify.Audit.report(self)
        result["groups_per_cell"] = result.pop("pairs_per_cell")
        return dict(result, seed=self.config["seed"], accuracy_only=True, frozen_rows=self.plan["frozen_rows"])

    def finish(self):
        require(
            len(self.cells) == len(SHAPES) and not (self.root / "profile.json").exists(),
            "Incomplete G4D or unexpected AUTO",
        )
        workers = [arm["worker"] for arm in self.arms]
        for cell in self.cells:
            review = bool(cell.get("review_reasons"))
            for data in cell["inputs"].values():
                _numbers(self.root / "g4d-values", workers, data)
                review |= any(r["status"] != "OK" for r in data["comparisons"].values())
                review |= any(
                    d["changed"] or d["later_unavailable"] or d["aligned"] != d["comparisons"]
                    for d in data["direct_decode"].values()
                )
            cell["status"] = "REVIEW" if review else "OK"
        result = g3_verify.Audit.finish(self)
        require(result["link"]["splits"] == sum(t["mode"] == "C" for t in self.sequence), "Wrong G4D split count")
        return dict(result, totals=_totals(self.cells, self.splits))


def verify(out):
    return g3_verify.verify(out, audit_type=Audit)


def _summary(result):
    from g4d_numeric import compact as metrics

    row = _comparison(result)
    if "numbers" in result:
        a, b = [metrics(m) for m in result["numbers"]]
        row["numbers"] = [a] if a == b else [a, b]
        row["same_numeric_summary"] = a == b
    return row


def compact(report):
    result = dict(report, cells=[])
    for cell in report.get("cells", []):
        inputs = {}
        for k, data in cell["inputs"].items():
            checks = {arm: _summary(r) for arm, r in data["comparisons"].items()}
            inputs[k] = dict(data, comparisons=checks)
        row = dict(cell, inputs=inputs)
        row.pop("scan", None)
        result["cells"].append(row)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--compact", action="store_true")
    args = parser.parse_args()
    result = verify(args.run_dir)
    print(json.dumps(compact(result) if args.compact else result, allow_nan=False, separators=(",", ":")))
    raise SystemExit(0 if result["status"] == "G4D_PASS" else 1)
