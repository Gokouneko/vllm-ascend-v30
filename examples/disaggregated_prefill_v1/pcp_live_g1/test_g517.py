# SPDX-License-Identifier: Apache-2.0
"""Exercise mirrored three-way PCP comparisons and reject incorrect AllGather evidence."""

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
import g59_inputs
import g513_verify
import g516_verify
import g517_verify
import launch_g5
from g5_plan import resolve, save, topology, trial_dir, trials
from g517_plan import METHODS, ORDERS
from test_g5_verify import _load
from test_g59_inputs import _Characters
from test_g516 import simulate as simulate_repeats
from test_launch_g1 import SHADOW


def simulate(root, spec, trial):
    simulate_repeats(root, spec, trial)
    route = resolve(topology(spec), trial, trial["suffix"])
    if route.width == 1:
        return
    folder = trial_dir(root, trial)
    first = {(4, 5, 6, 7): 1, (4, 5): 5, (6, 7): 13}[route.members]
    for rank, device in enumerate(route.order):
        path = folder / (f"helper-{device}.json" if rank else "worker.json")
        row = _load(path)
        row["g510"].update(created_trial=first, reused=trial["index"] != first)
        if trial["hot_method"] == "gather":
            row["g515"]["kv_calls"] = 28
            if trial["prefix_audit"]:
                row["g515"]["gathered_sha256"] = "a" * 64
        save(path, row)


class TestG517(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        stack = ExitStack()
        cls.addClassCleanup(stack.close)
        cls.root = Path(stack.enter_context(tempfile.TemporaryDirectory()))
        args = ["--g517", "--dry-run", "--exp-dir", str(SHADOW), "--model", "/local/qwen", "--out", str(cls.root)]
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

    def test_balanced_orders_and_collectives(self):
        report = self.report
        self.assertEqual(report["status"], "G517_PASS")
        self.assertEqual((report["trials"], report["pcp_trials"], report["groups_closed"]), (187, 135, 3))
        self.assertEqual((report["warmup_trials"], report["timing_trials"], report["audit_trials"]), (16, 144, 24))
        for device in self.spec["devices"]:
            rows = [r for r in report["cases"] if r["owner"] == device]
            self.assertEqual(Counter(c["order"] for c in rows), dict.fromkeys(ORDERS.values(), 1))
            for c in rows:
                slots = tuple(c["arms"])
                self.assertEqual(slots[-1], "audit")
                self.assertEqual([s[:-1] for s in slots[:3]], [s[:-1] for s in reversed(slots[3:-1])])
                for slot, arm in c["arms"].items():
                    method = "gather" if slot == "audit" else slot[:-1]
                    self.assertIn(method, METHODS)
                    self.assertEqual(arm["hot_method"], method)
                    self.assertIs(arm["readback"]["kv_checked"], slot == "audit")
                    self.assertIs(arm.get("gather_checked", False), slot == "audit")
                    for receipt in arm["exchange_by_device"].values():
                        self.assertEqual(receipt["kv_syncs"], 56)
                        self.assertEqual(receipt["kv_calls"], 28 if method == "gather" else 28 * len(c["shard_order"]))
        for block in report["by_length"].values():
            self.assertEqual(len(block["pairs"]), 11)
            self.assertEqual(set(block["timing"]), {"native_vs_layer", "native_vs_gather", "layer_vs_gather"})
            estimate = block["timing"]["layer_vs_gather"]["mixed_ms"]
            self.assertIn("layer_repeat_abs_median", estimate)
            self.assertIn("gather_repeat_abs_median", estimate)
            self.assertNotIn("native_repeat_abs_median", estimate)
            for metrics in block["timing"].values():
                self.assertEqual(metrics["append_ttft_ms"]["n"], 12)
        compact = json.dumps(report, separators=(",", ":"), allow_nan=False)
        for private in ("gathered_sha256", "prompt_ids", "output_ids"):
            self.assertNotIn(private, compact)
        with self.assertRaises(ValueError):
            g516_verify.verify(self.root)

    def test_no_double_count_or_audit_in_timing(self):
        case = deepcopy(self.report["cases"][0])
        for slot, value in (("layer1", 10), ("layer2", 12), ("gather1", 11), ("gather2", 7), ("audit", 999)):
            case["arms"][slot]["timing"]["session_ms"] = value
        score = g513_verify._timing([case], "session_ms", "layer", "gather")
        self.assertEqual((score["n"], score["faster"], score["faster_twice"], score["median_delta"]), (1, 1, 0, -2))
        case["comparisons"]["layer1_vs_gather1"]["same_inputs"]["reuse"] = False
        self.assertEqual(g513_verify._timing([case], "session_ms", "layer", "gather")["n"], 0)
        self.assertEqual(g513_verify._timing([case], "session_ms", "native", "gather")["n"], 1)

    def test_reject_changed_collective_or_audit(self):
        for slot, name, key, value in (
            ("audit", "helper-4", "gathered_sha256", "b" * 64),
            ("audit", "worker", "gathered_sha256", None),
            ("gather1", "helper-6", "gathered_sha256", "c" * 64),
            ("gather2", "worker", "kv_calls", 112),
            ("layer1", "helper-4", "kv_calls", 28),
            ("gather1", "helper-5", "kv_syncs", 112),
            ("layer2", "worker", "method", "gather"),
        ):
            trial = next(t for t in self.sequence if not t["warmup"] and t["slot"] == slot)
            path = trial_dir(self.root, trial) / f"{name}.json"
            original = _load(path)
            row = deepcopy(original)
            row["g515"][key] = value
            try:
                save(path, row)
                with self.subTest(slot=slot, name=name, key=key), self.assertRaises(ValueError):
                    g5_verify.verify_trial(self.root, self.spec, trial)
            finally:
                save(path, original)

    def test_collective_drift_flag(self):
        cases = deepcopy(self.report["cases"])
        cases[0]["comparisons"]["layer2_vs_gather2"]["same_outputs"] = False
        report = g517_verify._report(cases, "G517")
        self.assertEqual(report["status"], "G517_REVIEW")
        self.assertIn("collective_trajectory_changed", report["review_reasons"])
