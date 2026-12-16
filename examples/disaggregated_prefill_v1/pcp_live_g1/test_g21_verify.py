# SPDX-License-Identifier: Apache-2.0
"""Audit teardown and rehearsal evidence independently of the accelerator."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from g21_runtime import DEFERRED, LABELS, mode_for, wait_for_release
from g21_verify import verify
from test_g2_verify import capture_arm, save


def read(path):
    return json.loads(path.read_text())


def fixture(out, label, cfg):
    folder = out / label / mode_for(label)
    turns = capture_arm(folder, cfg)
    save(folder / "g21.json", {"label": label})
    worker = read(folder / "worker.json")
    append = turns["append"]
    start = append["send_ns"]
    duration = (append["first_ns"] - start) // 4
    worker.update(mixed_start_ns=start + duration, mixed_ms=duration / 1e6)
    when = start + duration * 2
    phase = "mixed" if folder.name == "C" else "none"
    if label in DEFERRED:
        phase = "reuse"
        when = turns["reuse"]["send_ns"]
        save(
            folder / "release.json", dict(label=label, request=worker["request"], reuse_request=worker["reuse_request"])
        )
    for name in ("worker", "helper") if folder.name == "C" else ("worker",):
        path = folder / f"{name}.json"
        record = worker if name == "worker" else read(path)
        record.update(
            g21_label=label, teardown_phase=phase, teardown_start_ns=when, teardown_end_ns=when + 1, teardown_ms=1e-6
        )
        if folder.name == "C":
            record["broadcasts"] = dict(wall_ms=[0.1] * 58, exchange_ms=[record["exchange_ms"] / 58] * 58)
            if label in DEFERRED and name == "helper":
                record["release_request"] = worker["reuse_request"]
        save(path, record)
    if label == "C2":
        path = folder / "warm_helper.json"
        save(path, dict(**read(path), rehearsal_ms=1, rehearsal_counts=[2048] * 28))
    return folder


class TestG21Verify(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        cfg = dict(seed=19884, background=2, bg_output=64, model="/m", d_device=9, helper_device=10)
        save(self.root / "config.json", cfg)
        self.paths = {label: fixture(self.root, label, cfg) for label in LABELS}

    def test_controlled_trial_and_partial_output(self):
        report = verify(self.root)
        self.assertEqual(report["status"], "G21_PASS", report["errors"])
        self.assertEqual(report["order"], list(LABELS))
        self.assertEqual(report["contrasts"]["C1_minus_C0"]["d_inline_teardown_ms"], -1e-6)
        self.assertEqual(report["contrasts"]["C2_minus_C1"]["h_rehearsal_ms"], 1)
        self.assertIsNone(report["contrasts"]["C2_minus_B2"]["bg_tpot_without_peak_ms"])
        self.assertNotIn("model", report["arms"]["C2"]["helper"])
        self.assertAlmostEqual(report["arms"]["C1"]["worker"]["broadcast_summary"]["d_to_h_kv_ms"], 28 / 58)
        part = verify(self.root, completed=LABELS[:2])
        self.assertEqual(part["status"], "G21_PARTIAL")
        self.assertEqual(list(part["metrics"]), ["B1", "C0"])
        self.assertEqual(part["contrasts"], {})
        self.assertEqual(verify(self.root, completed=("C0",))["status"], "G21_FAIL")

    def test_mistimed_teardown_missing_rehearsal_or_bad_trace(self):
        for label, name, change in (
            ("C1", "helper", dict(teardown_start_ns=1, teardown_end_ns=2)),
            ("C1", "worker", dict(teardown_phase="mixed")),
            ("C2", "warm_helper", dict(rehearsal_counts=[2048] * 27)),
            ("C0", "worker", dict(mixed_start_ns=0)),
            ("C0", "helper", dict(exchange_ms=7)),
            ("C2", "release", dict(reuse_request="unrelated")),
            ("B2", "g21", dict(label="B1")),
        ):
            with self.subTest(label=label, name=name):
                path = self.paths[label] / f"{name}.json"
                old = read(path)
                save(path, {**old, **change})
                report = verify(self.root)
                self.assertEqual(report["status"], "G21_FAIL", report)
                self.assertIn(label, report["errors"])
                self.assertFalse(report["contrasts"])
                save(path, old)

    def test_release_must_match_active_append_and_abort_breaks_wait(self):
        folder = self.paths["C1"]
        with self.assertRaisesRegex(ValueError, "identify"):
            wait_for_release(folder, "C1", "wrong")
        save(self.root / "skipped.json", {})
        with self.assertRaisesRegex(RuntimeError, "aborted"):
            wait_for_release(self.root, "C1", "unused")

    def test_prefix_change_suppresses_performance_deltas(self):
        path = self.paths["B2"] / "warm.json"
        save(path, {**read(path), "prefix_sha256": "b" * 64})
        report = verify(self.root)
        self.assertEqual(report["status"], "G21_REVIEW")
        self.assertFalse(report["outputs"]["B2"]["same_warm_prefix"])
        self.assertEqual(report["contrasts"], {})
