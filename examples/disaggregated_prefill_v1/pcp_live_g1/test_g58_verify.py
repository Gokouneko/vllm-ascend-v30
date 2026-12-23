# SPDX-License-Identifier: Apache-2.0
"""Audit small live G5.8 archives with real BF16 values and deliberately shuffled decode slots."""

import hashlib
import json
import sys
import tempfile
import unittest
from contextlib import ExitStack
from functools import partial
from pathlib import Path
from unittest.mock import patch

import g5_verify
import g53_numeric
import g58_verify
import launch_g5
import numpy as np
from g1_verify import LAYERS, digest
from g5_plan import resolve, save, topology, trial_dir, trials
from test_g5_verify import _capture, _load, _write_rows
from test_g54_verify import _receipt
from test_launch_g1 import SHADOW


def _persist(root, array):
    key = hashlib.sha256(array).hexdigest()
    array.tofile(root / "g53-values" / f"{key}.bin")
    return key


def _scores(root, token, maximum=1.0):
    vector = np.zeros(32000, dtype=np.float32)
    vector[token] = maximum
    return _persist(root, vector)


def _archive(root):
    (root / "g53-values").mkdir()
    args = ["--g58", "--model", "/fake", "--out", str(root), "--exp-dir", str(SHADOW), "--dry-run"]
    with patch.object(sys, "path", sys.path[:]):
        save(root / "plan.json", vars(launch_g5.parse(args)))
    spec = _load(root / "plan.json")
    folders = {}
    for t in trials(spec):
        arm = t["arm"]
        rows = _capture(root, dict(spec, seed=t["seed"]), t)
        folder = folders[t["source"], arm] = trial_dir(root, t)
        route = resolve(topology(spec), t, t["suffix"])
        state = dict(pid=50 + route.owner, group_id=200 + route.owner)
        save(folder / "warm.json", dict(_load(folder / "warm.json"), **state))
        worker = dict(_load(folder / "worker.json"), **state, g53_arm=arm)
        for bg in (r for r in rows if r["turn"] == "bg"):
            i = bg["index"]
            slot = i if t["mode"] == "B1" else 7 - i
            bg["output_ids"][32] = worker["top1"][slot] = 24000 + i
            bg["output_sha256"] = digest(bg["output_ids"])
        _write_rows(folder, rows)
        save(folder / "entry.json", worker)
        worker["g53_mixed_logits"] = [_scores(root, token) for token in worker["top1"]]
        gate = "n6144" if "n6144" in arm else "triton" if "triton" in arm else "original"
        operators = [] if gate == "original" else ["qkv", "out", "gate"]
        for rank, device in enumerate(route.order):
            path = folder / (f"helper-{device}.json" if rank else "worker.json")
            probe = dict(_receipt(dict(arm="split"), route, rank), arm=arm)
            if not rank and t["mode"] == "C":
                probe["layer_zero"]["decode"].reverse()
            receipt = dict(
                backend="triton",
                gate_impl=gate,
                operators=operators,
                rows=route.shard + (0 if rank else 8),
                counts={key: LAYERS if key in operators else 0 for key in ("qkv", "out", "gate", "down")},
            )
            save(path, dict(_load(path) if rank else worker, g54=probe, g55=receipt))
        kv = _persist(root, np.zeros((t["suffix"], 1, 1), dtype=np.uint16))
        save(
            folder / "g53-reuse.json",
            dict(
                request=worker["reuse_request"],
                append_request=worker["request"],
                pages_match=True,
                k=[kv] * LAYERS,
                v=[kv] * LAYERS,
                logits=_scores(root, 0),
            ),
        )
    return folders


class TestG58Verify(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        stack = ExitStack()
        cls.addClassCleanup(stack.close)
        cls.root = Path(stack.enter_context(tempfile.TemporaryDirectory()))
        cls.folders = _archive(cls.root)
        reduced = partial(g53_numeric.compare, heads=1, dim=1)
        stack.enter_context(patch.object(g53_numeric, "compare", reduced))

    def change(self, source, arm, file):
        path = self.folders[source, arm] / file
        self.addCleanup(path.write_bytes, path.read_bytes())
        return path, _load(path)

    def change_k(self, arm):
        path, capture = self.change(7, arm, "g53-reuse.json")
        kv = np.zeros((4096, 1, 1), dtype=np.uint16)
        kv[2] = 0x3F80
        capture["k"][3] = _persist(self.root, kv)
        save(path, capture)

    def test_different_slots_and_old_split_drift(self):
        self.change_k("split")
        report = g5_verify.verify(self.root)
        self.assertEqual((report["status"], report["trials"], report["pcp_trials"]), ("G58_PASS", 36, 20))
        self.assertEqual([case["owner"] for case in report["cases"]], [7, 5, 4, 6])
        self.assertEqual([len(case["shard_order"]) for case in report["cases"]], [4, 2, 4, 2])
        self.assertEqual(report["cases"][0]["comparisons"]["native_vs_split"]["changed_k_layers"], [3])
        d5 = report["cases"][1]["comparisons"]
        self.assertEqual(d5["native_n6144_vs_n6144"]["focus"]["slots"], [0, 7])
        self.assertEqual(d5["native_triton_vs_triton"]["incomparable_decode_streams"], [])
        self.assertTrue(d5["triton_vs_n6144"]["exact"])
        self.assertNotIn("output_ids", json.dumps(report, allow_nan=False))

    def test_equal_candidates_differ_from_original(self):
        for name in ("triton", "n6144"):
            for arm in (f"native_{name}", name, f"{name}_repeat"):
                self.change_k(arm)
        report = g58_verify.verify(self.root)
        self.assertEqual(report["status"], "G58_CANDIDATE")
        case = report["cases"][0]
        self.assertTrue(case["same_gate_results"])
        self.assertFalse(case["compatible"])
        self.assertEqual(case["comparisons"]["native_vs_n6144"]["kv"]["first_kv_layer"], 3)

    def test_each_candidate_consistent_but_gate_paths_disagree(self):
        for arm in ("native_n6144", "n6144", "n6144_repeat"):
            self.change_k(arm)
        report = g58_verify.verify(self.root)
        self.assertEqual(report["status"], "G58_REVIEW")
        case = report["cases"][0]
        self.assertTrue(all(row["consistent"] for row in case["candidates"].values()))
        self.assertFalse(case["same_gate_results"])

    def test_unfocused_background_drift_despite_same_generated_tokens(self):
        path, worker = self.change(7, "triton_repeat", "worker.json")
        worker["g53_mixed_logits"][6] = _scores(self.root, 24001, 2.0)
        save(path, worker)
        report = g58_verify.verify(self.root)
        self.assertEqual(report["status"], "G58_REVIEW")
        pair = report["cases"][0]["comparisons"]["triton_vs_triton_repeat"]
        self.assertTrue(pair["same_outputs"])
        self.assertEqual(pair["changed_comparable_decode_logits"], [1])
        self.assertFalse(pair["exact"])

    def test_native_repeat_drift_requires_review(self):
        self.change_k("native_repeat")
        report = g58_verify.verify(self.root)
        self.assertEqual(report["status"], "G58_REVIEW")
        self.assertFalse(report["cases"][0]["controls_exact"])

    def test_reject_wrong_worker_gate_or_absent_helper_evidence(self):
        for filename in ("helper-4.json", "worker.json"):
            with self.subTest(filename=filename):
                path, row = self.change(7, "n6144", filename)
                original = path.read_bytes()
                if filename.startswith("helper"):
                    del row["g55"]["gate_impl"]
                else:
                    row["g55"]["gate_impl"] = "triton"
                save(path, row)
                with self.assertRaises(ValueError):
                    g58_verify.verify(self.root)
                path.write_bytes(original)
