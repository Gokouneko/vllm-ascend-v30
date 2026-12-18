# SPDX-License-Identifier: Apache-2.0
"""Recompute MLP selections from L and verify the actual per-layer launches in E."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import g3_verify
import g4c_verify
import g4d_verify
from g1_verify import LAYERS, require
from g4e_plan import ARMS, OPS, candidates, choose, geometry


def _counts(data, layout):
    counts = data["counts"]
    require(isinstance(counts, dict) and set(counts) == set(OPS), "Missing per-operator counts")
    for op in OPS:
        expected = [block[1] for block in layout[op]]
        require(
            counts[op] == [expected] * LAYERS and all(type(x) is int for row in counts[op] for x in row),
            f"Wrong G4E {op} physical rows",
        )


class Audit(g4d_verify.Audit):
    version = "G4E"
    variants = ARMS
    contrasts = (("L", "E"),)

    def __init__(self, out):
        super().__init__(out)
        self.scan = {}
        self.selection = {}

    def _inner(self, data, side, t):
        n, suffix = t["background"], t["suffix"]
        if t["index"] == t["scan_index"]:
            require(
                side not in self.scan and t["append_arm"] == "L" and set(data) == {"counts", "first_bad"},
                "Expected a single G4E scan on L",
            )
            grid = candidates(side, n, suffix)
            _counts(data, dict.fromkeys(OPS, grid[-1]))
            self.scan[side] = dict(candidates=grid, first_bad=data["first_bad"])
            selection = choose(side, n, suffix, data["first_bad"])
            selection["baseline"] = grid[-1]
            selection["survivors"] = {op: data["first_bad"][op].count(None) for op in OPS}
            self.selection[side] = selection
        else:
            require(
                t["append_arm"] == "E" and set(data) == {"counts", "selected"} and side in self.selection,
                "Unexpected MLP scan or missing reference",
            )
            picked = self.selection[side]["selected"]
            require(
                data["selected"] == picked
                and all(type(x) is int for op in OPS for block in data["selected"][op] for x in block),
                "G4E layout changed after selection",
            )
            _counts(data, picked)

    def receipt(self, record, side, t):
        if side != "H":
            require(
                type(record["scan_index"]) is int and record["scan_index"] == t["scan_index"],
                "Wrong G4E reference index",
            )
        if side == "B1":
            return g4c_verify._receipt(record, side, t)
        probe = dict(record["projection_probe"])
        if t["index"] == t["scan_index"] or t["append_arm"] == "E":
            self._inner(probe.pop("mlp_probe"), side, t)
        rows = geometry(side, t["background"], t["suffix"], t["append_arm"])
        return g4c_verify._check_rows(dict(record, projection_probe=probe), side, t, rows)

    def _complete_cell(self):
        super()._complete_cell()
        require(set(self.selection) == {"D", "H"}, "Missing MLP rank")
        reasons = []
        if not all(result["stable"] for result in self.selection.values()):
            reasons.append("unstable_L_replay")
        if not any(any(result["saved_rows"].values()) for result in self.selection.values()):
            reasons.append("no_row_savings")
        self.cells[-1].update(scan=self.scan, selection=self.selection, review_reasons=reasons)
        self.scan, self.selection = {}, {}


def verify(out):
    return g3_verify.verify(out, audit_type=Audit)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--compact", action="store_true")
    args = parser.parse_args()
    report = verify(args.run_dir)
    print(json.dumps(g4d_verify.compact(report) if args.compact else report, allow_nan=False, separators=(",", ":")))
    raise SystemExit(0 if report["status"] == "G4E_PASS" else 1)
