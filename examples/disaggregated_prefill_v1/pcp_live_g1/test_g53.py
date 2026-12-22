# SPDX-License-Identifier: Apache-2.0
"""Check source seeds, per-arm overrides and deferred reuse sampling through the live worker methods."""

import importlib
import io
import sys
import unittest
from contextlib import redirect_stderr
from types import SimpleNamespace as NS
from unittest.mock import patch

import launch_g5
import torch
from g5_plan import resolve, topology, trials
from test_g2_layout import CFG
from test_g2_worker import WorkerFixture
from test_launch_g1 import SHADOW


class TestG53Plan(unittest.TestCase):
    def setUp(self):
        self.addCleanup(setattr, sys, "path", sys.path[:])
        self.args = ["--g53", "--model", "/fake", "--dry-run", "--out", "/fake/out", "--exp-dir", str(SHADOW)]

    def test_remap_preserves_input_and_owner_offset(self):
        for flags, owners in [([], [7, 5, 5, 7]), (["--devices", "0,1,2,3,4,5,6,7"], [7, 5, 1, 7])]:
            spec = vars(launch_g5.parse(self.args + flags))
            plan = trials(spec)
            self.assertEqual(len(set(t["port"] for t in plan)), 20)
            groups = [plan[i : i + 5] for i in range(0, 20, 5)]
            for group, owner, seed in zip(groups, owners, [19893, 19891, 19887, 19893]):
                self.assertEqual({(t["owner"], t["seed"]) for t in group}, {(owner, seed)})
                self.assertEqual([t["mode"] for t in group], ["B1", "C", "C", "C", "B1"])
                self.assertEqual([t["arm"] for t in group if t["pad_projections"]], ["padded"])
                for t in group:
                    route = resolve(topology(spec), t, t["suffix"])
                    self.assertEqual(route.width, t["suffix"] // 1024 if t["mode"] == "C" else 1)

    def test_reject_non_matching_controls(self):
        for flags in (["--g52"], ["--pad-projections"], ["--background", "4"], ["--seed", "19893"], ["--owners", "7"]):
            with self.subTest(flags=flags), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                launch_g5.parse(self.args + flags)


class TestG53Worker(WorkerFixture):
    def test_mixed_and_reuse_sampler_are_distinct(self):
        g5 = importlib.import_module("g5_worker")
        worker = g5.G5Worker()
        worker.model_runner = self.worker.model_runner
        worker._rank, worker._spec = 0, dict(g53=True)
        worker._g2_plan = dict(self.plan, mode="B1")
        worker._g2_folder = worker._g2_root = self.folder
        worker._g21_label, worker._g2_stack = "", self.stack
        step = g5.GroupAppend(
            self.folder, self.model, dict(self.armed, mode="B1"), self.output.scheduled_new_reqs[0], {}, CFG
        )
        step.prepare(["a", "b"], self.layout.pages[:4], None)
        step.record.update(g53_arm="native", committed=True)
        step.last = torch.randn(3, CFG.hidden).bfloat16()
        step.pages = self.layout.pages
        worker._g2_step = step
        worker.hidden = step.last
        worker.sample_tokens()
        self.assertEqual(len(step.record["g53_mixed_logits"]), 3)
        self.md.num_actual_tokens = CFG.block
        self.md.actual_seq_lengths_q = [CFG.block]
        self.md.seq_lens_list = [CFG.end + CFG.block]
        self.md.block_tables = self.md.block_tables[-1:]
        self.md.block_tables[0, -1] = 2
        self.md.slot_mapping = torch.tensor([4, 5])
        req = NS(req_id="reuse", prompt_token_ids=self.prompt + [1, 2], num_computed_tokens=CFG.end)
        output = NS(num_scheduled_tokens={"reuse": CFG.block}, scheduled_new_reqs=[req], inputs=(torch.zeros(2),))
        hidden = torch.randn(2, CFG.hidden).bfloat16()
        with (
            patch.object(worker, "_select", return_value=True),
            patch.object(self.model, "forward", return_value=hidden),
        ):
            worker.execute_model(output)
        self.assertTrue(worker._g2_done)
        self.assertIsNone(worker._g2_step)
        self.assertFalse((self.folder / "g53-reuse.json").exists())
        with patch.object(g5.NPUWorker, "sample_tokens", lambda w: self.model.compute_logits(w.hidden[-1:])):
            worker.sample_tokens()
        self.assertIsNone(worker._g53_pending)
        self.assertEqual(g5.read(self.folder, "g53-reuse")["request"], "reuse")
        self.assertEqual(g5.read(self.folder, "worker")["reuse_hit"], CFG.end)
