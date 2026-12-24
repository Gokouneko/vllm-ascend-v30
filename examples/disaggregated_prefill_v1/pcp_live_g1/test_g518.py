# SPDX-License-Identifier: Apache-2.0
"""Replay an AllGather projection comparison and verify both diagnostic paths on CPU."""

import json
import sys
import tempfile
import unittest
from collections import Counter
from contextlib import ExitStack
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

import g5_verify
import g55_verify
import g59_inputs
import g517_verify
import g518_verify
import launch_g5
from g5_plan import resolve, save, topology, trial_dir, trials
from g518_plan import AUDITS, ORDERS
from test_g5_verify import _load
from test_g59_inputs import _Characters
from test_g517 import simulate as simulate_gather
from test_launch_g1 import SHADOW


def simulate(root, spec, trial):
    simulate_gather(root, spec, trial)
    route = resolve(topology(spec), trial, trial["suffix"])
    if route.width == 1:
        return
    first = {(4, 5, 6, 7): 1, (4, 5): 6, (6, 7): 16}[route.members]
    folder = trial_dir(root, trial)
    for rank, device in enumerate(route.order):
        path = folder / (f"helper-{device}.json" if rank else "worker.json")
        row = _load(path)
        row["g510"].update(created_trial=first, reused=trial["index"] != first)
        save(path, row)


class TestG518(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        stack = ExitStack()
        cls.addClassCleanup(stack.close)
        cls.root = Path(stack.enter_context(tempfile.TemporaryDirectory()))
        args = ["--g518", "--dry-run", "--exp-dir", str(SHADOW), "--model", "/local/qwen", "--out", str(cls.root)]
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

    def test_three_arms_and_independent_audits(self):
        report = self.report
        self.assertEqual(report["status"], "G518_PASS")
        self.assertEqual((report["trials"], report["pcp_trials"], report["groups_closed"]), (215, 163, 3))
        self.assertEqual((report["warmup_trials"], report["timing_trials"], report["audit_trials"]), (20, 144, 48))
        self.assertEqual(Counter(t["arm"] for t in self.sequence), {"native": 52, "split": 80, "n6144": 83})
        for device in self.spec["devices"]:
            rows = [c for c in report["cases"] if c["owner"] == device]
            self.assertEqual(Counter(c["order"] for c in rows), dict.fromkeys(ORDERS.values(), 1))
            for c in rows:
                self.assertEqual(tuple(c["arms"])[-2:], AUDITS)
                for key, arm in c["arms"].items():
                    native = key.startswith("native")
                    tuned = "tuned" in key
                    audit = key in AUDITS
                    self.assertEqual(arm["hot_method"], "native" if native else "gather")
                    self.assertIs(arm["readback"]["kv_checked"], audit)
                    self.assertIs(arm.get("gather_checked", False), audit)
                    linear = arm["linear"]
                    self.assertEqual(linear["arm"], "native" if native else "n6144" if tuned else "split")
                    self.assertEqual(linear["operators"], ["qkv", "out", "gate"] if tuned else [])
                    self.assertEqual(linear["gate_impl"], "n6144" if tuned else "original")
                    self.assertEqual(len(linear["by_device"]), 1 if native else c["suffix"] // 1024)
                    for d, row in linear["by_device"].items():
                        height = (c["suffix"] if native else 1024) + (8 if int(d) == device else 0)
                        self.assertEqual(row["rows"], height)
                        n = 28 if tuned else 0
                        self.assertEqual(row["replacements"], dict(qkv=n, out=n, gate=n, down=0))
        for block in report["by_length"].values():
            self.assertEqual(len(block["pairs"]), 13)
            self.assertEqual(set(block["timing"]), {"native_vs_stock", "native_vs_tuned", "stock_vs_tuned"})
            for metrics in block["timing"].values():
                self.assertEqual(metrics["mixed_ms"]["n"], 12)
        compact = json.dumps(report, separators=(",", ":"), allow_nan=False)
        for private in ("gathered_sha256", "prompt_ids", "output_ids"):
            self.assertNotIn(private, compact)
        with self.assertRaises(ValueError):
            g517_verify.verify(self.root)

    def test_wrong_rank_implementation_rejected(self):
        for slot, name, field, value in (
            ("stock1", "worker", "g59_arm", "native"),
            ("stock2", "helper-4", "operators", ["qkv"]),
            ("tuned2", "worker", "gate_impl", "original"),
            ("audit_tuned", "helper-5", "counts", dict(qkv=28, out=28, gate=0, down=0)),
            ("audit_stock", "helper-6", "rows", 1032),
        ):
            trial = next(t for t in self.sequence if not t["warmup"] and t["slot"] == slot)
            path = trial_dir(self.root, trial) / f"{name}.json"
            original = _load(path)
            row = deepcopy(original)
            (row if field == "g59_arm" else row["g55"])[field] = value
            try:
                save(path, row)
                with self.subTest(slot=slot, name=name, field=field), self.assertRaises(ValueError):
                    g55_verify._operator_receipts(self.root, self.spec, trial, topology(self.spec))
            finally:
                save(path, original)

    def test_audit_isolation_and_operator_review(self):
        cases = deepcopy(self.report["cases"])
        case = cases[0]
        case["comparisons"]["stock2_vs_tuned2"]["same_outputs"] = False
        case["comparisons"]["audit_stock_vs_stock1"]["same_outputs"] = False
        case["comparisons"]["stock1_vs_tuned1"]["same_inputs"]["reuse"] = False
        for slot in AUDITS:
            case["arms"][slot]["timing"]["mixed_ms"] = 999999
        result = g518_verify._report(cases, "G518")
        self.assertEqual(result["status"], "G518_REVIEW")
        self.assertEqual(
            set(result["review_reasons"]),
            {"different_inputs", "operator_trajectory_changed", "audit_trajectory_changed"},
        )
        timing = result["by_length"][str(case["suffix"])]["timing"]
        self.assertEqual(timing["stock_vs_tuned"]["session_ms"]["n"], 11)
        self.assertEqual(timing["native_vs_tuned"]["session_ms"]["n"], 12)
        self.assertEqual(
            timing["stock_vs_tuned"]["mixed_ms"],
            self.report["by_length"][str(case["suffix"])]["timing"]["stock_vs_tuned"]["mixed_ms"],
        )
