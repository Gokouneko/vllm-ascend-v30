# SPDX-License-Identifier: Apache-2.0
"""Exercise G5.16 worker options and the native mixed-step clock on CPU."""

import importlib
import sys
import time
from contextlib import nullcontext
from unittest.mock import patch

import g5_plan
import launch_g5
import test_g513_worker
from test_g2_layout import CFG
from test_g2_worker import WorkerFixture
from test_launch_g1 import SHADOW


class TestG516Worker(WorkerFixture):
    def setUp(self):
        super().setUp()
        self.g5 = importlib.import_module("g5_worker")
        args = ["--g516", "--dry-run", "--exp-dir", str(SHADOW), "--model", "/local/qwen", "--out", str(self.folder)]
        with patch.object(sys, "path", sys.path[:]):
            self.spec = vars(launch_g5.parse(args))
        self.pool = g5_plan.topology(self.spec)
        self.sequence = g5_plan.trials(self.spec)

    def worker_for(self, trial):
        worker = self.g5.G5Worker()
        worker._spec = self.spec
        worker._trials, worker._index = [trial], 0
        worker._route = g5_plan.resolve(self.pool, trial, trial["suffix"])
        return worker

    def test_planned_options(self):
        seen = set()
        for trial in self.sequence:
            slot = trial["slot"]
            native = slot in ("native1", "native2")
            worker = self.worker_for(trial)
            seen.add(slot)
            with self.subTest(index=trial["index"], slot=slot):
                self.assertEqual(
                    worker._hot_options(),
                    dict(hot_method="native", poll_ms=0) if native else dict(hot_method="layer", poll_ms=1),
                )
                self.assertEqual(
                    worker._prefix_options(),
                    dict(prefix_method="native" if native else "packed", prefix_audit=slot in ("audit", "drain")),
                )
                self.assertEqual(worker._route.width, 1 if native else trial["suffix"] // 1024)
        self.assertEqual(seen, {"native1", "native2", "pcp1", "pcp2", "audit", "drain"})

    def test_reject_inconsistent_options(self):
        for slot, changed in (
            ("native1", dict(poll_ms=1)),
            ("native2", dict(prefix_method="packed")),
            ("pcp1", dict(poll_ms=True)),
            ("pcp1", dict(slot="poll", hot_method="serial")),
            ("pcp2", dict(poll_ms=10)),
            ("pcp2", dict(hot_method="serial")),
            ("pcp1", dict(slot="native1", poll_ms=0, hot_method="native")),
            ("pcp1", dict(prefix_method="indexed")),
            ("audit", dict(prefix_audit=False)),
            ("drain", dict(check="no_readback")),
        ):
            trial = next(t for t in self.sequence if t["slot"] == slot)
            worker = self.worker_for(dict(trial, **changed))
            with self.subTest(slot=slot, changed=changed), self.assertRaises(ValueError):
                worker._hot_options()
                worker._prefix_options()

    def test_native_mixed_clock(self):
        self.check_native_clock(deferred=False)

    def test_deferred_sampler_clock(self):
        self.check_native_clock(deferred=True)

    def check_native_clock(self, deferred):
        owner = test_g513_worker.TestPrefixControl.workers(self, 1, "native")[0]
        owner._spec = owner._active_spec = self.spec
        owner._pool = g5_plan.groups.FixedGroups(range(8), {}, CFG.block)
        trial = next(t for t in self.sequence if t["slot"] == "native1")
        owner._trials = [dict(trial, owner=7, suffix=8)]
        owner._g2_plan = dict(self.plan, mode="B1")
        owner._g21_label = ""
        owner._wire = owner._g2_channel = None
        self.g5.save(self.folder / "armed.json", dict(self.armed, mode="B1"))
        expected = self.oracle([layer.kv_cache.clone() for layer in self.layers])

        def native(ids, positions):
            for layer in self.model.model.layers:
                layer.self_attn.qkv_proj(expected)
            return expected

        def run():
            rows = self.model(*self.output.inputs)
            if deferred:
                owner.hidden = rows
                return None
            return self.model.compute_logits(rows[[0, 1, -1]])

        with (
            patch.object(self.g5, "owner_state", self.mod.owner_state),
            patch.object(
                self.g5.layout_checks, "check_prime", return_value=self.layout.pages[: CFG.prefix // CFG.block]
            ),
            patch.object(self.g5, "projections", return_value=nullcontext(dict(g59_arm="native", g55={}))),
            patch.object(self.model, "forward", native),
        ):
            owner._warm(self.folder, owner._g2_plan, self.model, "prime", None)
            before = time.monotonic_ns()
            logits = owner._mixed(run, self.output, self.folder, owner._g2_plan)
            if deferred:
                self.assertNotIn("logits_ready_ns", owner._g2_step.record["g516"])
                logits = owner.sample_tokens()
            after = time.monotonic_ns()
        record = owner._g2_step.record
        clock = record["g516"]
        self.assertLessEqual(before, clock["worker_entry_ns"])
        self.assertLessEqual(clock["worker_entry_ns"], clock["mixed_start_ns"])
        self.assertLessEqual(clock["mixed_start_ns"], clock["logits_ready_ns"])
        self.assertLessEqual(clock["logits_ready_ns"], after)
        self.assertEqual(record["top1"], logits.argmax(-1).tolist())
