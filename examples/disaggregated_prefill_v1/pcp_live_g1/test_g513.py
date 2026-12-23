# SPDX-License-Identifier: Apache-2.0
"""Replay an entire G5.13 run on CPU and check mirrored estimates and diagnostic isolation."""

import json
import os
import subprocess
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
import g59_verify
import g512_verify
import g513_verify
import launch_g1
import launch_g5
from g5_plan import save, trial_dir, trials
from g513_plan import ABBA, BAAB
from test_g5_verify import _load
from test_g59_inputs import _Characters
from test_g512 import simulate as make_archive
from test_launch_g1 import SHADOW


def simulate(root, spec, trial):
    make_archive(root, spec, trial)
    folder = trial_dir(root, trial)
    audit = trial["prefix_audit"]
    for name in ("warm", "open", "warm-*", "join-*", "helper-*"):
        for path in folder.glob(f"{name}.json"):
            record = _load(path)
            record["prefix_audit"] = audit
            if not audit and "prefix_sha256" in record:
                record["prefix_sha256"] = None
            save(path, record)
    if not audit:
        path = folder / "worker.json"
        worker = _load(path)
        prefix = worker["g512"]["prefix"]
        prefix["prefix_hash_ms"] = 0.0
        if trial["mode"] == "B1":
            prefix["prefix_gather_ms"] = 0.0
        save(path, worker)


class TestG513(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        stack = ExitStack()
        cls.addClassCleanup(stack.close)
        cls.root = Path(stack.enter_context(tempfile.TemporaryDirectory()))
        args = ["--g513", "--dry-run", "--exp-dir", str(SHADOW), "--model", "/local/qwen", "--out", str(cls.root)]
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

    def test_orders_and_receipts(self):
        report = self.report
        self.assertEqual(report["status"], "G513_PASS")
        self.assertEqual((report["trials"], report["pcp_trials"], report["groups_closed"]), (135, 83, 3))
        self.assertEqual((report["timing_trials"], report["audit_trials"]), (96, 24))
        self.assertEqual(report["prefix_match_basis"], "tokens")
        for d in self.spec["devices"]:
            cases = [c for c in report["cases"] if c["owner"] == d]
            self.assertEqual(Counter(c["order"] for c in cases), {"ABBA": 3, "BAAB": 3})
            for case in cases:
                arms = case["arms"]
                order = ABBA if case["order"] == "ABBA" else BAAB
                self.assertEqual(tuple(arms), (*order, "audit"))
                self.assertTrue(all(arms[k]["readback"]["reuse_hit"] == 8192 + case["suffix"] for k in arms))
                self.assertTrue(arms["audit"]["prefix_audit"])
                self.assertTrue(arms["audit"]["readback"]["kv_checked"])
                for slot in order:
                    self.assertFalse(arms[slot]["prefix_audit"])
                    self.assertFalse(arms[slot]["readback"]["kv_checked"])
                    self.assertEqual(arms[slot]["timing"]["prefix_hash_ms"], 0)
                self.assertTrue(all(pair["same_prefix"] is None for pair in case["comparisons"].values()))
        for block in report["by_length"].values():
            self.assertEqual(block["timing"]["session_ms"]["n"], 12)
            self.assertEqual(block["timing"]["reuse_check_ms"]["right_median"], 0)
            self.assertEqual(block["by_order"]["ABBA"]["cases"], 6)
        self.assertNotIn("prompt_ids", json.dumps(report, allow_nan=False))
        with self.assertRaises(ValueError):
            g512_verify.verify(self.root)

    def test_mirrored_mean_has_one_vote_and_excludes_audit(self):
        cases = deepcopy(self.report["cases"][:2])
        for case, values in zip(cases, ((10, 8, 20, 19), (10, 8, 16, 20))):
            for slot, ms in zip(ABBA, values):
                case["arms"][slot]["timing"]["session_ms"] = ms
            case["arms"]["audit"]["timing"]["session_ms"] = 9999
        score = g513_verify._timing(cases, "session_ms")
        self.assertEqual((score["n"], score["faster"], score["faster_twice"]), (2, 2, 1))
        self.assertEqual(score["median_delta"], -1.75)
        self.assertEqual(score["native_repeat_abs_median"], 9.5)
        cases[0]["comparisons"]["pcp1_vs_pcp2"]["same_inputs"]["reuse"] = False
        self.assertEqual(g513_verify._timing(cases, "session_ms")["n"], 1)
        self.assertEqual(g513_verify._timing(cases, "post_prime_ms")["n"], 1)
        self.assertEqual(g513_verify._timing(cases, "append_ttft_ms")["n"], 2)
        cases[1]["arms"]["pcp1"]["timing"]["session_ms"] = None
        self.assertEqual(g513_verify._timing(cases, "session_ms")["n"], 0)

    def test_missing_digest_cannot_prove_equality(self):
        record, turns = g5_verify.verify_trial(self.root, self.spec, self.sequence[12])
        source = (dict(reuse_leaked=False), record, turns)
        self.assertFalse(g59_verify._compare(source, source)["same_prefix"])
        for key in ("prime", "bg", "append"):
            other = deepcopy(turns)
            row = other[key][0] if key == "bg" else other[key]
            row["prompt_ids"][0] += 1
            pair = g59_verify._compare(source, (source[0], record, other), match_tokens=True)
            self.assertFalse(pair["same_inputs"]["append"])
            self.assertIsNone(pair["same_prefix"])

    def test_reject_wrong_modes_and_missing_diagnostics(self):
        for index, name, change in (
            (12, "warm", dict(prefix_sha256="e" * 64)),
            (13, "helper-4", dict(prefix_audit=True)),
            (13, "join-4", dict(prefix_audit=True)),
            (13, "warm-4", dict(prefix_sha256="a" * 64)),
            (16, "warm", dict(prefix_sha256=None)),
            (16, "worker", dict(kv_checked=False)),
        ):
            trial = self.sequence[index]
            path = trial_dir(self.root, trial) / f"{name}.json"
            original = _load(path)
            try:
                save(path, {**original, **change})
                with self.subTest(index=index, name=name), self.assertRaises(ValueError):
                    g5_verify.verify_trial(self.root, self.spec, trial)
            finally:
                save(path, original)

    def test_wrong_prefix_phase(self):
        for index, key, value in (
            (12, "prefix_gather_ms", 1),
            (13, "prefix_broadcast_ms", 0),
            (13, "prefix_hash_ms", 1),
            (16, "prefix_hash_ms", 0),
        ):
            t = self.sequence[index]
            _, turns = g5_verify.verify_trial(self.root, self.spec, t)
            worker = _load(trial_dir(self.root, t) / "worker.json")
            worker["g512"]["prefix"][key] = value
            with self.assertRaisesRegex(ValueError, "prefix timing"):
                g512_verify._timing(t, worker, turns)

    def test_review_and_preview(self):
        cases = deepcopy(self.report["cases"])
        cases[0]["comparisons"]["pcp1_vs_pcp2"]["same_outputs"] = False
        cases[1]["comparisons"]["audit_vs_pcp2"]["same_outputs"] = False
        report = g513_verify._report(cases)
        self.assertEqual(report["review_reasons"], ["audit_trajectory_changed", "repeat_trajectory_changed"])
        env = dict(os.environ, MODEL="/local/qwen", EXP=str(SHADOW), OUT=str(self.root / "preview"), P_DEVICE="8")
        raw = subprocess.check_output(
            ["bash", str(launch_g1.HERE / "run_g513.sh"), "--dry-run", "--devices", "0,1,2,3"], env=env, text=True
        )
        self.assertIn("G513 seed=19886 trials=135 rules=2048:2,4096:4", raw)
        self.assertEqual(raw.count("prefix_audit=False"), 104)
        self.assertEqual(raw.count("prefix_audit=True"), 31)
        self.assertFalse(Path(env["OUT"]).exists())
