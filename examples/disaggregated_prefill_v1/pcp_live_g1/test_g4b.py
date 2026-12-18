# SPDX-License-Identifier: Apache-2.0
"""Verify the full G4B archive with layer and rank specific failure cases."""

from __future__ import annotations

import json
import unittest
from unittest.mock import patch

import launch_g4b
from g1_verify import LAYERS
from g4_plan import SHAPES
from g4b_plan import OPS, candidates, choose
from g4b_summary import compact
from g4b_verify import verify
from g22_plan import trial_dir
from test_g2_verify import save
from test_g4 import AutoFixture
from test_g4a import _receipts as base_receipts
from test_g22_verify import read


def _scan(side, n, suffix):
    grid = candidates(side, n, suffix)
    first = {op: [None] * len(grid) for op in OPS}
    first["qkv"][0] = 27
    first["o"][:-1] = [0] * (len(grid) - 1)
    if side == "H":
        first["mlp"][0:2] = [3, 5]
    return first


def _receipts(folder, trial, turns, decision):
    base_receipts(folder, trial, turns, decision)
    n, suffix = trial["background"], trial["suffix"]
    arm = trial["append_arm"]
    worker = read(folder / "worker.json")
    worker["search_index"] = trial["search_index"]
    if arm != "B1":
        helper = read(folder / "helper.json")
        for side, record in (("D", worker), ("H", helper)):
            probe = record["projection_probe"]
            grid = candidates(side, n, suffix)
            start = grid[0][0]
            if trial["index"] == trial["search_index"]:
                probe["search"] = _scan(side, n, suffix)
            if arm == "L":
                choices = {"qkv": grid[1], "o": grid[-1], "mlp": grid[0 if side == "D" else 2]}
            else:
                choices = dict.fromkeys(OPS, grid[-1])
            probe["padded"] = {op: [*choices[op], start, LAYERS] for op in (OPS if side == "H" else ("qkv",))}
            if side == "D":
                worker["row_plan"] = choices
                worker["g4"]["mlp_rows"] = [[choices["mlp"][0]]] * LAYERS
        if trial["cell"] == 1 and arm == "L" and trial["pair"] == 2:
            worker["g4"]["append_state"]["h_k"][7] = "b" * 64
        save(folder / "helper.json", helper)
    save(folder / "worker.json", worker)


class TestChoice(unittest.TestCase):
    def test_smallest_passing_shape_and_unstable_full_replay(self):
        for suffix, n in SHAPES:
            for side in ("D", "H"):
                grid = candidates(side, n, suffix)
                local = suffix // 2 + (n if side == "D" else 0)
                self.assertEqual(grid, sorted(set(grid)))
                self.assertTrue(all(0 <= start <= height - local and height <= n + suffix for height, start in grid))
                scan = _scan(side, n, suffix)
                plan = choose(side, n, suffix, scan)
                self.assertEqual(plan["chosen"]["qkv"], list(grid[1]))
                self.assertEqual(plan["saved_rows"]["o"], 0)
                scan["o"][-1] = 0
                unstable = choose(side, n, suffix, scan)
                self.assertFalse(unstable["stable"])
                self.assertEqual(unstable["saved_rows"], dict.fromkeys(OPS, 0))
                for bad in (-1, LAYERS, True, "1"):
                    scan["o"][-1] = bad
                    with self.assertRaises(ValueError):
                        choose(side, n, suffix, scan)


class TestG4B(AutoFixture):
    expected_status = "G4B_REVIEW"

    def test_full_launch_digest_and_reconstruction(self):
        with patch("test_g4._records", _receipts):
            out, report = self.run_review(launch_g4b.main, None)
        self.assertEqual(report["trials_completed"], 36)
        self.assertEqual((report["link"]["splits"], report["link"]["calls"]), (24, 1421))
        self.assertEqual(report["by_arm"]["F"]["append_matched"], 12)
        self.assertEqual(report["by_arm"]["L"]["append_matched"], 11)
        self.assertEqual(read(out / "summary.json"), compact(report))
        self.assertLess((out / "summary.json").stat().st_size, 40000)
        self.assertEqual(json.loads(json.dumps(verify(out))), report)
        bad = compact(report)["cells"][1]["comparisons"]["L"]
        self.assertEqual(bad["append"]["paired"]["differences"][0]["first_kv_layer"], {"h_k": 7})
        self.assertIn("append_state", bad["review_reasons"])
        self.assertNotIn("metrics", json.dumps(report))
        # A change to a source trial, a later height, or a search index must be detectable offline.
        for trial, filename, field in (
            (0, "worker.json", "search"),
            (2, "helper.json", "offset"),
            (3, "worker.json", "mlp"),
            (4, "worker.json", "source"),
        ):
            path = trial_dir(self.root, self.sequence[trial]) / filename
            data = read(path)
            old = read(path)
            if field == "search":
                data["projection_probe"]["search"]["qkv"][0] = None
            elif field == "offset":
                data["projection_probe"]["padded"]["mlp"][1] = 0
            elif field == "mlp":
                data["g4"]["mlp_rows"][-1][0] += 1
            else:
                data["search_index"] += 1
            save(path, data)
            self.assertEqual(verify(out)["status"], "G4B_FAIL", field)
            save(path, old)
