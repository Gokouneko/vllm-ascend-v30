# SPDX-License-Identifier: Apache-2.0
"""Recompute the G4B geometry from each rank's first F execution and verify both L trials."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import g3_verify
import g4a_verify
from g1_verify import LAYERS, require
from g4a_compare import check_receipt
from g4b_plan import OPS, ORDER, candidates, choose


class Audit(g4a_verify.Audit):
    version = "G4B"

    def __init__(self, out):
        super().__init__(out)
        self.selection = {}
        self.search = {}

    @staticmethod
    def variants(suffix):
        return ORDER

    def _receipt(self, record, side, summary):
        arm, n, suffix = summary["append_arm"], summary["background"], summary["suffix"]
        source = summary["search_index"]
        if side != "H":
            require(type(record["search_index"]) is int and record["search_index"] == source, "Wrong G4B search index")
        if side == "B1":
            require("row_plan" not in record, "Native control cannot select split heights")
            return super()._receipt(record, side, summary)
        probe = dict(record["projection_probe"])
        grid = candidates(side, n, suffix)
        if summary["index"] == source:
            require(side not in self.selection and arm == "F", "Duplicate or missing initial F")
            search = probe.pop("search")
            self.selection[side] = choose(side, n, suffix, search)
            self.search[side] = dict(candidates=grid, first_difference=search)
        rows = self.selection[side]["chosen"] if arm == "L" else dict.fromkeys(OPS, list(grid[-1]))
        local = suffix // 2 + (n if side == "D" else 0)
        names = OPS if side == "H" else ("qkv",)
        expected = {op: [*rows[op], local, LAYERS] for op in names}
        check_receipt(probe, side, arm, expected)
        if side == "D":
            require(
                record["row_plan"] == rows
                and all(type(v) is int for pair in record["row_plan"].values() for v in pair),
                "D did not execute the frozen heights",
            )
        return rows["o"][0], rows["mlp"][0]

    def _metadata(self, suffix, n, comparisons):
        selection, search = self.selection, self.search
        self.selection, self.search = {}, {}
        baseline, compact = comparisons["F"], comparisons["L"]
        if not all(s["stable"] for s in selection.values()):
            for arm in (baseline, compact):
                arm["review_reasons"].append("unstable_full_replay")
                arm["status"] = "REVIEW"
        if not (baseline["append"]["complete_match"] and baseline["projections"]["complete_match"]):
            compact["review_reasons"].append("full_reference_difference")
        if not any(any(s["saved_rows"].values()) for s in selection.values()):
            compact["review_reasons"].append("full_heights_only")
        if compact["review_reasons"]:
            compact["status"] = "REVIEW"
        return dict(selection=selection, search=search)


def verify(out):
    return g3_verify.verify(out, audit_type=Audit)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    result = verify(parser.parse_args().run_dir)
    print(json.dumps(result, allow_nan=False, indent=2))
    raise SystemExit(0 if result["status"] == "G4B_PASS" else 1)
