# SPDX-License-Identifier: Apache-2.0
"""Recheck shape-specific candidates, native repeats, blinded calibration and AUTO receipts."""

from __future__ import annotations

import unittest
from collections import Counter
from unittest.mock import patch

import launch_g4r
from g2_bootstrap import engine
from g4_plan import SHAPES, pair_counts, trials
from g4r_verify import verify
from g22_plan import trial_dir
from test_g2_verify import save
from test_g4 import AutoFixture, _capture
from test_g22_verify import read


class TestG4RPlan(unittest.TestCase):
    def test_projection_pads_only_local_rows_and_preserves_bias_contract(self):
        import torch

        project = engine("projection").local_output_projection
        x = torch.arange(12).reshape(3, 4).bfloat16()

        def call(z):
            self.assertEqual(z.shape, (6, 4))
            self.assertTrue(torch.equal(z[:3], x))
            self.assertFalse(z[3:].any())
            return z + 1, None

        out, bias = project(call, x, 6)
        self.assertIsNone(bias)
        self.assertTrue(torch.equal(out, x + 1))
        with self.assertRaises(ValueError):
            project(lambda z: (z, 1), x, 6)

    def test_order_and_coverage(self):
        sequence = trials(dict(g3=True, g4r=True, lengths=[2048, 3072, 4096], backgrounds=[8, 16], pairs=4))
        self.assertEqual(len(sequence), 172)
        self.assertEqual(sequence[0]["mode"], "C")
        for i, shape in enumerate(SHAPES):
            for phase, count in pair_counts(True, shape).items():
                rows = [t for t in sequence if t["phase"] == phase and t["cell"] == i]
                self.assertEqual(len(rows), 2 * count)
                self.assertEqual(Counter(t["mode"] for t in rows[::2])["B1"], count // 2)
                self.assertEqual([t["pair"] for t in rows[::2]], list(range(1, count + 1)))


class TestG4R(AutoFixture):
    expected_status = "G4R_REVIEW"

    def test_all_native_is_review_and_preserves_the_full_report(self):
        # Reproduce the original G4 outcome by making every timed split slower.
        with patch("test_g4._capture", lambda trial, *args: _capture(dict(trial, phase="validation"), *args)):
            out, report = self.run_review(launch_g4r.main, None)
        self.assertEqual(report["auto_modes"], dict(B1=36))
        self.assertEqual(report["auto_switches"], 0)
        self.assertEqual(report["link"]["calls"], 29 + 50 * 58)
        self.assertTrue(all(c["validation"]["outcome"] == "native_control" for c in report["cells"]))
        self.assertEqual(verify(out)["status"], self.expected_status)

    def test_automatic_admission_matches_the_probed_path(self):
        out, r = self.run_review(launch_g4r.main, None)
        self.assertEqual(r["trials_completed"], 172)
        self.assertEqual(r["frozen_after_trials"], 100)
        self.assertEqual(r["auto_modes"], dict(C=24, B1=12))
        self.assertEqual(r["link"]["calls"], 29 + 74 * 58)
        self.assertEqual(r["cells"][0]["trace"]["replay"]["changed"]["S"], 4)
        self.assertEqual(r["cells"][0]["reason"], "admit")
        self.assertEqual(r["cells"][2]["reason"], "accuracy")
        self.assertTrue(r["cells"][2]["trace"]["unstable_repeat"])
        self.assertEqual(r["cells"][3]["candidate"], "OS")
        self.assertEqual(r["cells"][3]["validation"]["modes"], dict(C=4))
        self.assertEqual(r["cells"][5]["candidate"], "M")
        self.assertEqual(r["cells"][5]["validation"]["modes"], dict(C=4))
        # Reject leakage of diagnostic work into timing, incorrect O height, or a swapped recipe.
        for phase, key, value in (
            ("calibration", "replay", {}),
            ("trace", "o_rows", [2056] * 28),
            ("validation", "g4_label", "S"),
        ):
            t = next(t for t in self.sequence if t["cell"] == 3 and t["mode"] != "B1" and t["phase"] == phase)
            path = trial_dir(self.root, t) / "worker.json"
            original = read(path)
            changed = read(path)
            target = changed if key == "g4_label" else changed["g4"]
            target[key] = value
            save(path, changed)
            self.assertEqual(verify(out)["status"], "G4R_FAIL", phase)
            save(path, original)
