# SPDX-License-Identifier: Apache-2.0
"""Exercise polling controls, per-rank transfer accounting, and the full G5.15 verifier."""

import sys
import tempfile
import unittest
from collections import Counter
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import g5_verify
import g59_inputs
import launch_g5
from g5_plan import save, trial_dir, trials
from g514_plan import HOT
from test_g5_verify import _load
from test_g59_inputs import _Characters
from test_g514 import simulate as simulate_prefix
from test_launch_g1 import SHADOW


def simulate(root, spec, trial):
    simulate_prefix(root, spec, trial)
    folder = trial_dir(root, trial)
    method = trial["hot_method"]
    for name in ("warm", "open", "warm-*", "join-*", "helper-*"):
        for path in folder.glob(f"{name}.json"):
            save(path, dict(_load(path), poll_ms=trial["poll_ms"], hot_method=method))
    if trial["mode"] == "B1":
        return
    for path in [folder / "worker.json", *folder.glob("helper-*.json")]:
        row = _load(path)
        kv_calls = row["calls"] - 2
        row["exchange_ms"] = 2.0
        row["g515"] = dict(
            method=method,
            kv_calls=kv_calls,
            layers=28,
            kv_syncs=2 * kv_calls if method == "serial" else 56,
            ids_exchange_ms=0.5,
            kv_exchange_ms=1.25,
            hidden_exchange_ms=0.25,
        )
        save(path, row)


class TestG515(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        stack = ExitStack()
        cls.addClassCleanup(stack.close)
        cls.root = Path(stack.enter_context(tempfile.TemporaryDirectory()))
        args = ["--g515", "--dry-run", "--exp-dir", str(SHADOW), "--model", "/local/qwen", "--out", str(cls.root)]
        with patch.object(sys, "path", sys.path[:]):
            save(cls.root / "plan.json", vars(launch_g5.parse(args)))
        cls.spec = _load(cls.root / "plan.json")
        cls.sequence = trials(cls.spec)
        tokenizer = _Characters.from_file("/local/qwen/tokenizer.json")
        tokenizer.no_padding()
        tokenizer.no_truncation()
        stack.enter_context(patch.object(g59_inputs, "_tokenizer", return_value=tokenizer))
        stack.enter_context(patch.object(g59_inputs, "score", return_value=True))
        for trial in cls.sequence:
            simulate(cls.root, cls.spec, trial)
        cls.report = g5_verify.verify(cls.root)

    def test_same_prefix_and_one_change_per_comparison(self):
        report = self.report
        self.assertEqual(report["status"], "G515_PASS")
        self.assertEqual((report["trials"], report["pcp_trials"], report["groups_closed"]), (143, 115, 3))
        self.assertEqual((report["timing_trials"], report["audit_trials"]), (96, 24))
        for suffix, block in report["by_length"].items():
            cases = [c for c in report["cases"] if c["suffix"] == int(suffix)]
            for position in zip(*(list(c["arms"])[:4] for c in cases)):
                self.assertEqual(Counter(position), dict.fromkeys(HOT, 3))
            for case in cases:
                for name, method, poll in (
                    ("packed", "serial", 10),
                    ("poll", "serial", 1),
                    ("layer", "layer", 1),
                    ("audit", "layer", 1),
                ):
                    row = case["arms"][name]
                    self.assertEqual((row["hot_method"], row["poll_ms"]), (method, poll))
                    self.assertEqual(row["transport"]["data_calls"], 7)
                    self.assertIs(row["readback"]["kv_checked"], name == "audit")
                    self.assertEqual(set(row["exchange_by_device"]), set(map(str, case["shard_order"])))
            pairs = block["pairs"]
            self.assertNotIn("timing", pairs["layer_vs_audit"])
            self.assertEqual(pairs["native_vs_layer"]["timing"]["kv_exchange_ms"]["median_delta"], 1.25)
            self.assertEqual(pairs["poll_vs_layer"]["timing"]["ids_exchange_ms"]["n"], 12)
            self.assertEqual(pairs["packed_vs_poll"]["timing"]["hidden_exchange_ms"]["median_delta"], 0)

    def test_bad_polling_or_layer_records_are_rejected(self):
        trial = next(t for t in self.sequence if not t["warmup"] and t["slot"] == "layer")
        folder = trial_dir(self.root, trial)
        for name, key, value in (
            ("open", "poll_ms", 10),
            ("warm-4", "hot_method", "serial"),
            ("join-6", "poll_ms", True),
            ("worker", "kv_calls", 28),
            ("worker", "kv_syncs", 224),
            ("helper-5", "method", "serial"),
            ("helper-4", "kv_exchange_ms", 3),
            ("helper-6", "ids_exchange_ms", -1),
        ):
            path = folder / f"{name}.json"
            original = _load(path)
            row = _load(path)
            row.get("g515", row)[key] = value
            try:
                save(path, row)
                with self.subTest(name=name, key=key), self.assertRaisesRegex(ValueError, "G5.15"):
                    g5_verify.verify_trial(self.root, self.spec, trial)
            finally:
                save(path, original)
