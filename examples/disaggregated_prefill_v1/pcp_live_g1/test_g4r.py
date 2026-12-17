# SPDX-License-Identifier: Apache-2.0
"""Recheck shape-specific candidates, native repeats, blinded calibration and AUTO receipts."""

from __future__ import annotations

import json
import unittest
from collections import Counter
from unittest.mock import patch

import launch_g4r
from g2_bootstrap import engine
from g4_plan import SHAPES, pair_counts, trials
from g4r_append import KV, append_summary
from g4r_verify import verify
from g22_plan import trial_dir
from test_g2_verify import save
from test_g4 import AutoFixture, _capture, _records
from test_g22_verify import read


class TestG4RPlan(unittest.TestCase):
    def test_append_excludes_different_inputs_and_distinguishes_reuse(self):
        def record():
            return dict(
                turns={k: dict(prompt_ids=[1], output_ids=[2, 3]) for k in ("append", "reuse")},
                trace=dict(append_state=dict.fromkeys(KV, ["a", "b"]) | {"last_hidden": "c"}),
                summary=dict(pair=1),
            )

        a, b = record(), record()
        b["turns"]["append"]["prompt_ids"] = [4]
        report = append_summary([(a, b)])
        self.assertEqual(report["paired"]["aligned"], 0)
        self.assertFalse(report["complete_match"])
        b["turns"]["append"]["prompt_ids"] = [1]
        b["turns"]["append"]["output_ids"][0] = 4
        b["turns"]["reuse"]["prompt_ids"] = [4]
        row = append_summary([(a, b)])["paired"]["differences"][0]
        self.assertEqual(row["first_output"], 0)
        self.assertEqual(row["first_reuse_output"], "different_input")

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

    def test_accuracy_only_preserves_identical_decode_and_finds_append_drift(self):
        def records(folder, t, turns, decision):
            self.assertTrue(t["accuracy_only"] and t["phase"] == "trace")
            _records(folder, t, turns, decision)
            path = folder / "worker.json"
            worker = read(path)
            worker["accuracy_only"] = True
            data = worker["g4"]
            state = {key: ["a" * 64] * 28 for key in KV}
            data["append_state"] = dict(**state, last_hidden="a" * 64)
            if worker["mode"] == "B1":
                data["replay"]["repeat_o"][0][0] = "a" * 64
            if t["index"] == 0:
                data["append_state"]["h_v"][3] = "c" * 64
                data["append_state"]["last_hidden"] = "d" * 64
            save(path, worker)

        with patch("test_g4._records", records):
            out, r = self.run_review(lambda args: launch_g4r.main([*args, "--accuracy-only"]), None)
        self.assertTrue(r["accuracy_only"])
        self.assertEqual((r["trials_completed"], r["link"]["splits"], r["link"]["calls"]), (28, 14, 29 + 14 * 58))
        self.assertFalse((self.root / "profile.json").exists())
        self.assertNotIn("auto_modes", r)
        self.assertNotIn("metrics", json.dumps(r))
        for digest in ("a" * 64, "c" * 64, "d" * 64):
            self.assertNotIn(digest, json.dumps(r["cells"]))
        self.assertEqual(len(r["cells"]), 6)
        cell = r["cells"][0]
        self.assertEqual(cell["review_reasons"], ["append_state"])
        self.assertEqual(cell["trace"]["diagnosis"]["paired"]["changed"], 0)
        self.assertEqual(cell["trace"]["position_review"]["routes"], {"B1-S": 4})
        self.assertEqual(cell["append"]["paired"]["matched"], 3)
        first = cell["append"]["paired"]["differences"][0]
        self.assertIsNone(first["first_output"])
        self.assertEqual(first["first_kv_layer"], dict(d_k=None, d_v=None, h_k=None, h_v=3))
        self.assertTrue(first["last_hidden_changed"])
        self.assertEqual(cell["append"]["native_repeat"]["matched"], 6)
        self.assertEqual(cell["append"]["candidate_repeat"]["matched"], 3)
        self.assertEqual(json.loads(json.dumps(verify(out))), r)

        path = trial_dir(self.root, self.sequence[0]) / "worker.json"
        worker = read(path)
        state = worker["g4"]["append_state"]
        state["h_v"][3] = state["last_hidden"] = "a" * 64
        save(path, worker)
        self.assertEqual(verify(out)["status"], "G4R_PASS")
        state["h_v"].pop()
        save(path, worker)
        self.assertEqual(verify(out)["status"], "G4R_FAIL")
        del worker["g4"]["append_state"]
        save(path, worker)
        self.assertEqual(verify(out)["status"], "G4R_FAIL")

    def test_all_native_is_review_and_preserves_the_full_report(self):
        # Reproduce the original G4 outcome by making every timed split slower.
        with patch("test_g4._capture", lambda trial, *args: _capture(dict(trial, phase="validation"), *args)):
            out, report = self.run_review(launch_g4r.main, None)
        self.assertEqual(report["auto_modes"], dict(B1=36))
        self.assertEqual(report["auto_switches"], 0)
        self.assertEqual(report["link"]["calls"], 29 + 50 * 58)
        self.assertTrue(all(c["validation"]["outcome"] == "native_control" for c in report["cells"]))
        self.assertEqual(report["cells"][0]["validation"]["position_review"]["routes"], {"B1-B1": 16})
        self.assertEqual(verify(out)["status"], self.expected_status)

    def test_automatic_admission_matches_the_probed_path(self):
        out, r = self.run_review(launch_g4r.main, None)
        self.assertEqual(r["trials_completed"], 172)
        self.assertEqual(r["frozen_after_trials"], 100)
        self.assertEqual(r["auto_modes"], dict(C=24, B1=12))
        self.assertEqual(r["link"]["calls"], 29 + 74 * 58)
        self.assertEqual(r["cells"][0]["trace"]["replay"]["changed"]["S"], 4)
        self.assertEqual(r["cells"][0]["trace"]["diagnosis"]["missing_streams"], [])
        self.assertNotIn("append", r["cells"][0])
        self.assertEqual(r["cells"][0]["reason"], "admit")
        self.assertEqual(r["cells"][2]["reason"], "accuracy")
        self.assertTrue(r["cells"][2]["trace"]["unstable_repeat"])
        self.assertEqual(r["cells"][3]["candidate"], "OS")
        self.assertEqual(r["cells"][3]["validation"]["modes"], dict(C=4))
        for phase, count in (("trace", 2), ("calibration", 4), ("validation", 4)):
            info = r["cells"][3][phase]["position_review"]
            self.assertEqual(info["routes"], {"B1-OS": count})
            self.assertEqual(info["positions"], {"same": 8 * count})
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
