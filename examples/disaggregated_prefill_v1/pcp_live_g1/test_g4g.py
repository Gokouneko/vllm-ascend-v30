# SPDX-License-Identifier: Apache-2.0
"""Exercise balanced timing, additive attribution, masked windows and reconstruction without hardware."""

from __future__ import annotations

import json
import unittest
from collections import Counter
from itertools import permutations
from unittest.mock import patch

import g4g_plan
import g4g_verify
import launch_g4g
from g1_verify import digest
from g4g_windows import _window
from test_g4 import AutoFixture, _capture
from test_g4f import _receipts
from test_g22_verify import read


def _branch(trial, mode, folder, config):
    turns = _capture(trial, mode, folder, config)
    if (trial["cell"], trial["pair"], trial["g4f_arm"]) == (0, 1, "E"):
        row = turns["bg"][1]
        row["output_ids"][68] += 1
        row["output_sha256"] = digest(row["output_ids"])
    return turns


class TestPlan(unittest.TestCase):
    def test_all_orders_within_each_half_and_input(self):
        for cell in range(2):
            for start in (1, 2, 13, 14):
                orders = Counter(g4g_plan.order(cell, j) for j in range(start, start + 12, 2))
                self.assertEqual(orders, Counter(permutations(("B1", "R", "E"))))

    def test_missing_gap_masks_whole_trial(self):
        row = dict(chunks=[[0, 2], [1000, 1]])
        item = dict(turns=dict(bg=[row], append=dict(send_ns=10, first_ns=20)))
        self.assertIsNone(_window(item))


class TestG4G(AutoFixture):
    expected_status = "G4G_REVIEW"

    def test_balanced_triples_preserve_exclusions_and_all_127_gaps(self):
        with patch("test_g4._capture", _branch), patch("test_g4._records", _receipts):
            out, report = self.run_review(launch_g4g.main, None)
        self.assertEqual(report["trials_completed"], 150)
        self.assertEqual((report["link"]["calls"], report["link"]["splits"]), (2929, 50))
        self.assertEqual(report["groups"], {"timing": 48, "warmup": 2})
        self.assertEqual(report["totals"]["B1_vs_R"]["valid"], 48)
        for label in ("B1_vs_E", "R_vs_E"):
            self.assertEqual(report["totals"][label]["valid"], 47)
        first = report["cells"][0]
        self.assertEqual(first["events"]["B1_vs_E"]["same_position_late"], 1)
        windows = first["windows"]
        self.assertEqual(windows["coverage"]["E"]["peaks_within_32_40"], 8 * 24)
        self.assertEqual(windows["B1_vs_R"]["all"]["mean_contribution_ms"], [0] * 4)
        effect = windows["native_mean_vs_E"]
        self.assertEqual(effect["matched"]["groups"], 23)
        self.assertEqual([x["groups"] for x in effect["by_e_slot"]], [8] * 3)
        self.assertEqual(effect["all"]["mean_gap_delta_ms"], [0, -2.5, 0, 0])
        self.assertAlmostEqual(effect["all"]["mean_tpot_ms"], -20 / 127, places=6)
        compact = read(out / "summary.json")
        self.assertEqual(compact, g4g_verify.compact(report))
        self.assertEqual(report, json.loads(json.dumps(g4g_verify.verify(out))))
        self.assertEqual(g4g_verify.verify(out, g4f=True)["status"], "G4F_FAIL")
