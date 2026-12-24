# SPDX-License-Identifier: Apache-2.0
"""Verify a complete G5.14 CPU archive including transport receipts and independent audit."""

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
import g514_verify
import launch_g5
from g5_plan import resolve, save, topology, trial_dir, trials
from g514_plan import TIMED
from test_g5_verify import _load
from test_g59_inputs import _Characters
from test_g513 import simulate as simulate_prefix
from test_launch_g1 import SHADOW


def simulate(root, spec, trial):
    simulate_prefix(root, spec, trial)
    folder = trial_dir(root, trial)
    route = resolve(topology(spec), trial, trial["suffix"])
    method = trial["prefix_method"]
    for name in ("warm", "open", "warm-*", "join-*", "helper-*"):
        for path in folder.glob(f"{name}.json"):
            save(path, dict(_load(path), prefix_method=method))
    if route.width == 1:
        return
    first = {(4, 5, 6, 7): 1, (4, 5): 6, (6, 7): 16}[route.members]
    piece = _load(folder / "worker.json")["g512"]["prefix"]["prefix_broadcast_ms"]
    for rank, device in enumerate(route.order):
        path = folder / (f"helper-{device}.json" if rank else "worker.json")
        row = _load(path)
        row["g510"].update(created_trial=first, reused=trial["index"] != first)
        stats = dict(
            method=method,
            data_calls=7 if method == "packed" else 28,
            data_bytes=896 * 1024**2,
            first_collective_ms=piece / 5,
            collective_ms=piece / 2,
            runs=0,
            verified_layers=0,
        )
        if rank:
            warm = folder / f"warm-{device}.json"
            save(warm, dict(_load(warm), transport=stats))
        else:
            row["g512"]["transport"] = dict(
                stats,
                peer_wait_ms=piece / 10,
                runs=0 if method == "indexed" else 4,
                verified_layers=28 if trial["prefix_audit"] else 0,
            )
        save(path, row)


class TestG514(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        stack = ExitStack()
        cls.addClassCleanup(stack.close)
        cls.root = Path(stack.enter_context(tempfile.TemporaryDirectory()))
        args = ["--g514", "--dry-run", "--exp-dir", str(SHADOW), "--model", "/local/qwen", "--out", str(cls.root)]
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

    def test_balance_and_audit_isolation(self):
        report = self.report
        self.assertEqual(report["status"], "G514_PASS")
        self.assertEqual((report["trials"], report["pcp_trials"], report["groups_closed"]), (143, 115, 3))
        self.assertEqual((report["timing_trials"], report["audit_trials"]), (96, 24))
        for suffix, group in report["by_length"].items():
            orders = [tuple(c["arms"])[:-1] for c in report["cases"] if c["suffix"] == int(suffix)]
            for position in zip(*orders):
                self.assertEqual(Counter(position), dict.fromkeys(TIMED, 3))
            neighbours = Counter(pair for order in orders for pair in zip(order, order[1:]))
            self.assertEqual(neighbours, {(a, b): 3 for a in TIMED for b in TIMED if a != b})
            for key, pair in group["pairs"].items():
                self.assertEqual("timing" in pair, not key.endswith("_audit"))
            self.assertEqual(group["pairs"]["native_vs_packed"]["timing"]["mixed_ms"]["median_delta"], -2)
        for case in report["cases"]:
            for slot, row in case["arms"].items():
                t = row["timing"]
                self.assertAlmostEqual(t["prefix_broadcast_ms"], t["prefix_collective_ms"] + t["prefix_prepare_ms"])
                self.assertIs(row["readback"]["kv_checked"], slot == "audit")

    def test_unmatched_reuse_and_audit_drift(self):
        rows = deepcopy(self.report["cases"])
        pair = rows[0]["comparisons"]["native_vs_packed"]
        pair["same_inputs"]["reuse"] = False
        rows[0]["comparisons"]["packed_vs_audit"]["same_outputs"] = False
        review = g514_verify._report(rows, label="G514", variants=(*TIMED, "audit"))
        self.assertEqual(review["review_reasons"], ["audit_trajectory_changed", "different_inputs"])
        timing = review["by_length"]["4096"]["pairs"]["native_vs_packed"]["timing"]
        self.assertEqual((timing["session_ms"]["n"], timing["warm_ms"]["n"]), (11, 12))

    def test_missing_or_malformed_prefix_receipts(self):
        trial = next(t for t in self.sequence if not t["warmup"] and t["slot"] == "audit")
        folder = trial_dir(self.root, trial)
        for name, change in (
            ("warm-4", dict(data_bytes=0)),
            ("warm-5", dict(data_calls=28)),
            ("warm-6", dict(method="spans")),
            ("worker", dict(runs=0)),
            ("worker", dict(verified_layers=27)),
            ("worker", dict(first_collective_ms=-1)),
            ("worker", dict(collective_ms=1e8)),
            ("worker", dict(peer_wait_ms=1e8)),
        ):
            path = folder / f"{name}.json"
            original = _load(path)
            modified = deepcopy(original)
            (modified["g512"] if name == "worker" else modified)["transport"].update(change)
            try:
                save(path, modified)
                pool = topology(self.spec)
                task = g59_inputs.build(self.spec["model"], trial["seed"], trial["suffix"])
                with self.subTest(name=name, change=change), self.assertRaisesRegex(ValueError, "G5.14"):
                    g514_verify._observe(self.root, self.spec, pool, trial, {}, {(4, 5, 6, 7): 1}, task)
            finally:
                save(path, original)
