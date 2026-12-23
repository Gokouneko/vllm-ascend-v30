# SPDX-License-Identifier: Apache-2.0
"""Run the G5.11 readback plan and verify the placement of both checks with CPU data."""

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
import launch_g1
import launch_g5
from g5_plan import resolve, save, topology, trial_dir, trials
from g510_plan import CHECKS
from test_g2_layout import CFG
from test_g2_worker import WorkerFixture
from test_g5_verify import _load, _write_rows
from test_g59 import _simulate
from test_g59_inputs import _Characters
from test_launch_g1 import SHADOW


def simulate(root, spec, trial):
    _simulate(root, spec, trial)
    folder = trial_dir(root, trial)
    route = resolve(topology(spec), trial, trial["suffix"])
    variant, index = trial["variant"], trial["index"]
    check = "serial" if variant == "drain" else trial["check"]
    duration = {"native": 0, "serial": 100, "batched": 3}[check] * 1_000_000
    rows = [json.loads(line) for line in (folder / "requests.jsonl").read_text().splitlines()]
    prime, reuse = rows[0], rows[2]
    for key in ("first_ns", "last_ns", "done_ns"):
        reuse[key] += duration
    reuse["chunks"] = [[t + duration, n] for t, n in reuse["chunks"]]
    _write_rows(folder, rows)
    for rank, device in enumerate(route.order):
        path = folder / (f"helper-{device}.json" if rank else "worker.json")
        record = _load(path)
        if not rank:
            record["g511"] = dict(
                check=check,
                checked_tensors=56 if route.width > 1 else 0,
                warm_start_ns=prime["send_ns"],
                warm_end_ns=prime["last_ns"],
                check_start_ns=reuse["send_ns"],
                check_end_ns=reuse["send_ns"] + duration,
            )
        if route.width > 1:
            first = {(4, 5, 6, 7): 1, (4, 5): 4, (6, 7): 10}[route.members]
            record["g510"] = dict(
                variant=variant,
                created_trial=first,
                reused=index != first,
                closed=variant == "drain",
                setup_ms=0,
                release_ms=0,
            )
        save(path, record)


class TestReadbackPlan(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        stack = ExitStack()
        cls.addClassCleanup(stack.close)
        cls.root = Path(stack.enter_context(tempfile.TemporaryDirectory()))
        args = ["--g511", "--dry-run", "--exp-dir", str(SHADOW), "--model", "/local/qwen", "--out", str(cls.root)]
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

    def test_plan_and_lifetime(self):
        self.assertEqual(self.report["status"], "G511_PASS")
        self.assertEqual(self.report["trials"], 87)
        self.assertEqual(self.report["pcp_trials"], 59)
        self.assertEqual(self.report["groups_closed"], 3)
        for owner in self.spec["devices"]:
            cases = [row for row in self.report["cases"] if row["owner"] == owner]
            self.assertCountEqual([tuple(c["arms"]) for c in cases], list(itertools.permutations(CHECKS)))
            for case in cases:
                for key in ("serial", "batched"):
                    arm = case["arms"][key]
                    self.assertEqual(arm["readback"], dict(check=key, checked_tensors=56))
                    self.assertTrue(all(link["reused"] and not link["closed"] for link in arm["links"]))
        self.assertNotIn("check_start_ns", json.dumps(self.report, allow_nan=False))
        with self.assertRaises(ValueError):
            g510_verify.verify(self.root)

    def test_check_time_and_pair_filters(self):
        for block in self.report["by_length"].values():
            timing = block["pairs"]["serial_vs_batched"]["timing"]
            self.assertEqual(timing["reuse_check_ms"]["median_delta"], -97)
            self.assertEqual(timing["reuse_check_ms"]["faster"], 12)
            self.assertEqual(timing["bg_peak_mean_ms"]["n"], 0)
        cases = deepcopy(self.report["cases"])
        pair = cases[0]["comparisons"]["serial_vs_batched"]
        pair["same_inputs"]["reuse"] = pair["eligible"]["reuse"] = pair["same_outputs"] = False
        report = g510_verify._report(cases, label="G511", variants=CHECKS)
        self.assertEqual(report["status"], "G511_REVIEW")
        self.assertIn("readback_trajectory_changed", report["review_reasons"])
        timing = report["by_length"]["4096"]["pairs"]["serial_vs_batched"]["timing"]
        for metric in ("reuse_check_ms", "reuse_ttft_minus_check_ms", "reuse_after_first_ms", "session_ms"):
            self.assertEqual(timing[metric]["n"], 11)
        self.assertEqual(timing["append_ttft_ms"]["n"], 12)

    def test_reject_incomplete_or_out_of_window_readback(self):
        trial = self.sequence[14]
        folder = trial_dir(self.root, trial)
        _, turns = g5_verify.verify_trial(self.root, self.spec, trial)
        worker = _load(folder / "worker.json")
        for change in (
            dict(checked_tensors=55),
            dict(check="serial"),
            dict(warm_end_ns=turns["reuse"]["send_ns"]),
            dict(check_start_ns=turns["prime"]["last_ns"]),
            dict(check_end_ns=turns["reuse"]["first_ns"] + 1),
            dict(check_end_ns=False),
        ):
            wrong = dict(worker, g511={**worker["g511"], **change})
            with self.subTest(change=change), self.assertRaises(ValueError):
                g511_verify._timing(trial, wrong, turns)

    def test_preview(self):
        env = dict(os.environ, MODEL="/local/qwen", EXP=str(SHADOW), OUT=str(self.root / "preview"), P_DEVICE="8")
        raw = subprocess.check_output(
            ["bash", str(launch_g1.HERE / "run_g511.sh"), "--dry-run", "--devices", "0,1,2,3"], env=env, text=True
        )
        self.assertIn("G511 seed=19886 trials=87 rules=2048:2,4096:4", raw)
        self.assertNotIn("variant=inline", raw)
        for name in ("serial", "batched"):
            self.assertEqual(raw.count(f"variant=resident check={name}"), 28)
        self.assertFalse(Path(env["OUT"]).exists())


class TestReadbackWorker(WorkerFixture):
    def test_both_methods_verify_before_reuse_and_release_references(self):
        g5 = importlib.import_module("g5_worker")
        req = SimpleNamespace(req_id="reuse", num_computed_tokens=CFG.end, prompt_token_ids=self.prompt + [1, 2])
        for check in CHECKS:
            split = check != "native"
            armed = dict(self.armed, mode="C" if split else "B1")
            step = g5.GroupAppend(self.folder, self.model, armed, self.output.scheduled_new_reqs[0], {}, CFG)
            step.sampled = True
            step.record.update(committed=True, kv_checked=False, g511=dict(check=check))
            step.pages = self.mixed().pages
            step.written = (
                [[pool[[8, 9, 11, 10]].flatten(0, 1) for pool in layer.kv_cache] for layer in step.layers]
                if split
                else None
            )
            fn = "verify_append_batched" if check == "batched" else "verify_append"
            with patch.object(g5.append_execution, fn, wraps=getattr(g5.append_execution, fn)) as verify:
                step.verify_reuse(req, CFG.block)
                self.assertEqual(verify.call_count, int(split))
            record = _load(self.folder / "worker.json")
            self.assertEqual(record["kv_checked"], split)
            self.assertIsNone(step.written)
            audit = record["g511"]
            self.assertEqual(audit["checked_tensors"], 2 * CFG.layers if split else 0)
            self.assertLessEqual(audit["check_start_ns"], audit["check_end_ns"])
