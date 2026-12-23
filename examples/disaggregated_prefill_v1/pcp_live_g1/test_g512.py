# SPDX-License-Identifier: Apache-2.0
"""Require full paired KV evidence while measuring a separately labelled timing control."""

import importlib
import itertools
import json
import os
import subprocess
import sys
import tempfile
import unittest
from contextlib import ExitStack
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import g5_verify
import g59_inputs
import g510_verify
import g511_verify
import g512_verify
import launch_g1
import launch_g5
from g5_plan import save, trial_dir, trials
from g510_plan import CONTROLS
from test_g2_layout import CFG
from test_g2_worker import WorkerFixture
from test_g5_verify import _load
from test_g59_inputs import _Characters
from test_g511 import simulate as make_archive
from test_launch_g1 import SHADOW


def simulate(root, spec, trial):
    # Reuse the same client and link fixture. Give the omitted check zero simulated duration.
    check = "batched" if trial["check"] == "drain" else trial["check"]
    make_archive(root, spec, dict(trial, check="native" if check == "no_readback" else check))
    path = trial_dir(root, trial) / "worker.json"
    record = _load(path)
    trace = record.pop("g511")
    split = trial["mode"] == "C"
    piece = (trace["warm_end_ns"] - trace["warm_start_ns"]) / 1e7
    prefix = dict(prefix_hash_ms=piece, prefix_gather_ms=piece, prefix_broadcast_ms=0, prefix_ack_ms=0)
    if split:
        prefix.update(prefix_broadcast_ms=piece, prefix_ack_ms=piece)
    trace.update(
        check=check,
        checked_tensors=56 if check == "batched" else 0,
        retained_tensors=56 if split else 0,
        release_start_ns=trace["check_end_ns"],
        prefix=prefix,
    )
    record.update(g512=trace, kv_checked=check == "batched")
    save(path, record)


class TestControlPlan(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        stack = ExitStack()
        cls.addClassCleanup(stack.close)
        cls.root = Path(stack.enter_context(tempfile.TemporaryDirectory()))
        args = ["--g512", "--dry-run", "--exp-dir", str(SHADOW), "--model", "/local/qwen", "--out", str(cls.root)]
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

    def test_balanced_arms_and_exact_partner(self):
        self.assertEqual(self.report["status"], "G512_PASS")
        self.assertEqual(self.report["paired_full_checks"], 24)
        self.assertEqual(self.report["timing_only_trials"], 28)
        self.assertEqual(self.report["groups_closed"], 3)
        for owner in self.spec["devices"]:
            cases = [c for c in self.report["cases"] if c["owner"] == owner]
            self.assertCountEqual([tuple(c["arms"]) for c in cases], list(itertools.permutations(CONTROLS)))
            for case in cases:
                for method in CONTROLS:
                    arm = case["arms"][method]
                    self.assertEqual(arm["readback"]["reuse_hit"], case["suffix"] + 8192)
                    self.assertEqual(arm["readback"]["retained_tensors"], 0 if method == "native" else 56)
                    self.assertEqual(arm["readback"]["checked_tensors"], 56 if method == "batched" else 0)
                    self.assertEqual(arm["readback"]["kv_checked"], method == "batched")
                    t = arm["timing"]
                    self.assertAlmostEqual(t["session_ms"], t["prime_to_last_ms"] + t["post_prime_ms"])
                    self.assertAlmostEqual(t["reuse_check_ms"], t["reuse_compare_ms"] + t["reuse_release_ms"])
        for case in self.report["drain"]:
            self.assertTrue(case["arms"]["drain"]["readback"]["kv_checked"])
        self.assertNotIn("check_start_ns", json.dumps(self.report, allow_nan=False))
        with self.assertRaises(ValueError):
            g511_verify.verify(self.root)

    def test_mismatched_reuse_input_excludes_later_timings(self):
        cases = deepcopy(self.report["cases"])
        pair = cases[0]["comparisons"]["batched_vs_no_readback"]
        pair["same_inputs"]["reuse"] = pair["eligible"]["reuse"] = False
        report = g510_verify._report(cases, label="G512", variants=CONTROLS)
        self.assertEqual(report["status"], "G512_REVIEW")
        timing = report["by_length"]["4096"]["pairs"]["batched_vs_no_readback"]["timing"]
        for key in ("reuse_ttft_ms", "reuse_check_ms", "reuse_compare_ms", "post_prime_ms", "session_ms"):
            self.assertEqual(timing[key]["n"], 11)
        self.assertEqual(timing["prefix_hash_ms"]["n"], 12)
        self.assertEqual(timing["reuse_compare_ms"]["median_delta"], -3)

    def test_reject_invented_or_missing_checks(self):
        for index in (13, 14, 84):
            trial = self.sequence[index]
            path = trial_dir(self.root, trial) / "worker.json"
            worker = _load(path)
            try:
                save(path, dict(worker, kv_checked=not worker["kv_checked"]))
                with self.assertRaises(ValueError):
                    g5_verify.verify_trial(self.root, self.spec, trial)
            finally:
                save(path, worker)
        old = dict(self.spec, g511=True, g512=False)
        with self.assertRaisesRegex(ValueError, "Missing G5 commit"):
            g5_verify.verify_trial(self.root, old, self.sequence[14])

    def test_reject_bad_phase_times_or_coverage(self):
        trial = self.sequence[14]
        path = trial_dir(self.root, trial) / "worker.json"
        worker = _load(path)
        _, turns = g5_verify.verify_trial(self.root, self.spec, trial)
        for fields in (
            dict(retained_tensors=54),
            dict(checked_tensors=56),
            dict(check="batched"),
            dict(prefix=dict(worker["g512"]["prefix"], prefix_hash_ms=float("nan"))),
            dict(prefix=dict(worker["g512"]["prefix"], prefix_broadcast_ms=0)),
            dict(release_start_ns=turns["prime"]["last_ns"]),
        ):
            wrong = dict(worker, g512={**worker["g512"], **fields})
            with self.subTest(fields=fields), self.assertRaises(ValueError):
                g512_verify._timing(trial, wrong, turns)

    def test_preview(self):
        env = dict(os.environ, MODEL="/local/qwen", EXP=str(SHADOW), OUT=str(self.root / "preview"), P_DEVICE="8")
        raw = subprocess.check_output(
            ["bash", str(launch_g1.HERE / "run_g512.sh"), "--dry-run", "--devices", "0,1,2,3"], env=env, text=True
        )
        self.assertIn("G512 seed=19886 trials=87 rules=2048:2,4096:4", raw)
        for name in ("no_readback", "batched"):
            self.assertEqual(raw.count(f"variant=resident check={name}"), 28)
        self.assertFalse(Path(env["OUT"]).exists())


class TestReadbackControl(WorkerFixture):
    def step(self, method):
        g5 = importlib.import_module("g5_worker")
        armed = dict(self.armed, mode="B1" if method == "native" else "C")
        step = g5.ReadbackControl(self.folder, self.model, armed, self.output.scheduled_new_reqs[0], {}, CFG)
        step.sampled = True
        step.record.update(committed=True, kv_checked=False, g512=dict(check=method))
        step.pages = self.mixed().pages
        step.written = None
        if step.split:
            step.written = [[pool[[8, 9, 11, 10]].flatten(0, 1) for pool in layer.kv_cache] for layer in step.layers]
        return step

    def test_skip_only_diagnostic_readback(self):
        g5 = importlib.import_module("g5_worker")
        req = SimpleNamespace(req_id="reuse", num_computed_tokens=CFG.end, prompt_token_ids=self.prompt + [1, 2])
        for check in CONTROLS:
            step = self.step(check)
            fn = g5.append_execution.verify_append_batched
            with patch.object(g5.append_execution, "verify_append_batched", wraps=fn) as verify:
                step.verify_reuse(req, CFG.block)
                self.assertEqual(verify.call_count, int(check == "batched"))
            self.assertIsNone(step.written)
            record = _load(self.folder / "worker.json")
            self.assertEqual(record["kv_checked"], check == "batched")
            self.assertEqual(record["reuse_hit"], CFG.end)
            audit = record["g512"]
            self.assertEqual(audit["checked_tensors"], 2 * CFG.layers if check == "batched" else 0)
            self.assertLessEqual(audit["check_start_ns"], audit["release_start_ns"])
            self.assertLessEqual(audit["release_start_ns"], audit["check_end_ns"])

    def test_reject_bad_hit_missing_write_and_corrupted_twin(self):
        step = self.step("no_readback")
        req = SimpleNamespace(req_id="reuse", num_computed_tokens=CFG.end - 1, prompt_token_ids=self.prompt + [1, 2])
        with self.assertRaisesRegex(ValueError, "exact append"):
            step.verify_reuse(req, CFG.block)
        step.written.pop()
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            step.check_commit()
        step = self.step("batched")
        step.written[-1][1].add_(1)
        with self.assertRaisesRegex(RuntimeError, "KV readback mismatch"):
            step.check_commit()
        self.assertFalse(step.record["kv_checked"])
