# SPDX-License-Identifier: Apache-2.0
"""Exercise early and deferred prefix delivery with the same four CPU decoder workers."""

import importlib
import sys
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from copy import deepcopy
from dataclasses import replace
from functools import partial
from threading import Barrier
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import g5_plan
import launch_g5
import test_g513_worker
import torch
from test_g2_execution import cpu_mixed
from test_g2_layout import CFG
from test_g2_worker import WorkerFixture
from test_g5_execution import cpu_wires
from test_launch_g1 import SHADOW


class TestG524Worker(WorkerFixture):
    def setUp(self):
        super().setUp()
        self.g5 = importlib.import_module("g5_worker")

    def test_real_plan_worker_settings(self):
        self.check_plan("--g524", (2048, 3072, 4096))

    def test_long_plan_worker_settings(self):
        self.check_plan("--g525", (4096, 8192))

    def check_plan(self, stage, lengths):
        args = [stage, "--dry-run", "--exp-dir", str(SHADOW), "--model", "/local/qwen", "--out", str(self.folder)]
        worker = self.g5.G5Worker()
        with patch.object(sys, "path", sys.path[:]):
            worker._spec = vars(launch_g5.parse(args))
        pool = g5_plan.topology(worker._spec)
        worker._trials = g5_plan.trials(worker._spec)
        seen = set()
        for trial in worker._trials:
            worker._index = trial["index"]
            worker._route = g5_plan.resolve(pool, trial, trial["suffix"])
            phase = trial["prefix_phase"]
            seen.add((trial["owner"], trial["suffix"], phase))
            local = phase == "native"
            self.assertEqual(worker._route.width, 1 if local else 4)
            self.assertEqual(
                worker._hot_options(), dict(hot_method="native" if local else "gather", poll_ms=int(not local))
            )
            audit = trial["slot"] in ("audit_early", "audit_late", "drain")
            self.assertEqual(
                worker._prefix_options(),
                dict(prefix_phase=phase, prefix_audit=audit, prefix_method="native" if local else "packed"),
            )
        self.assertEqual(seen, {(d, n, p) for d in (7, 4) for n in lengths for p in ("native", "prime", "append")})
        trial = next(t for t in worker._trials if t["slot"] == "audit_late")
        worker._route = g5_plan.resolve(pool, trial, trial["suffix"])
        worker._index = 0
        worker._trials = [dict(trial, prefix_phase="prime")]
        with self.assertRaises(ValueError):
            worker._hot_options()

    def tiny_group(self, phase, audit, stage="g524"):
        # Scale the real batch down to 2 decode streams + 8 append tokens, retaining all four physical ranks.
        g5 = self.g5
        workers = test_g513_worker.TestPrefixControl.workers(self, 4, "batched" if audit else "no_readback")
        owner = workers[0]
        trial = owner._trials[0]
        trial.update(
            prefix_phase=phase,
            prefix_method="packed",
            arm="split",
            operators=[],
            projections=[],
            gate_impl="original",
            pad_projections=False,
        )
        owner._spec.update(g513=False, g59_trial=trial, background=2, linear_backend="original", pad_projections=False)
        owner._spec[stage] = True
        cfg = replace(CFG, layers=4)
        self.model.model.layers.extend(deepcopy(self.model.model.layers))
        self.layers = g5.attention_layers(self.model, cfg)
        route = owner._route
        wires = cpu_wires(route, cfg)
        for worker, wire in zip(workers, wires):
            worker._cfg = cfg
            worker._pool = None
            worker._g21_label = ""
            worker._g2_channel = worker._wire = worker._g524_pending = worker._g511_warm = None
            worker._hot_options = lambda: dict(hot_method="gather", poll_ms=1)
            worker._trial_link = Mock(return_value=nullcontext(wire))
            wire.lifecycle = dict(reused=True)
            comm = wire.warm.comm.comm
            comm.rank, comm.world_size = route.members.index(worker._device), route.width
            if worker._rank:
                worker.model_runner = NS(get_model=Mock(return_value=deepcopy(self.model)))

        inputs = [None] * route.width
        barrier = Barrier(route.width, timeout=5)

        def bind(comm):
            def gather(send, recv, stream):
                inputs[comm.rank] = send
                barrier.wait()
                torch.stack(inputs, out=recv)
                barrier.wait()

            return gather

        enter = self.stack.enter_context
        enter(patch("g517_link._bind", bind))
        enter(patch.object(torch, "npu", NS(current_stream=lambda: Mock()), create=True))
        enter(patch.object(g5, "resolve", return_value=route))
        enter(patch.object(self.mod, "owner_state", lambda w, m: dict(model=m, visible=str(w._device))))
        enter(patch.object(g5, "owner_state", self.mod.owner_state))
        enter(patch.object(g5.execution, "helper_forward", partial(g5.execution.helper_forward, attention=cpu_mixed)))
        enter(patch.object(g5.execution, "GroupForward", partial(g5.execution.GroupForward, attention=cpu_mixed)))
        g5.save(self.folder / "armed.json", self.armed)
        return workers

    def prime(self, owner):
        md = NS(
            num_actual_tokens=1,
            causal=True,
            seq_lens_list=[CFG.prefix],
            actual_seq_lengths_q=[1],
            block_tables=self.md.block_tables[-1:],
            slot_mapping=torch.tensor([15]),
        )
        owner._warm(self.folder, self.plan, self.model, "prime", dict.fromkeys(self.metadata, md))

    def append(self, owner):
        def run():
            hidden = self.model(*self.output.inputs)
            return self.model.compute_logits(hidden[[0, 1, -1]])

        return owner._mixed(run, self.output, self.folder, self.plan)

    def exercise(self, phase, audit, stage="g524"):
        g5 = self.g5
        owner, *helpers = self.tiny_group(phase, audit, stage)
        expected = self.oracle([layer.kv_cache.clone() for layer in self.layers])
        with ThreadPoolExecutor(max_workers=3) as pool:
            tasks = [pool.submit(helper._help, "wake") for helper in helpers]
            for worker in helpers:
                g5.wait_record(self.folder, f"join-{worker._device}", 3)
            self.prime(owner)
            if phase == "append":
                self.assertFalse((self.folder / "open.json").exists())
                self.assertFalse((self.folder / "warm.json").exists())
                owner._trial_link.assert_not_called()
            else:
                self.assertTrue((self.folder / "warm.json").exists())
            logits = self.append(owner)
            for task in tasks:
                task.result(timeout=5)
        self.assertTrue(torch.equal(logits, 2 * expected[[0, 1, -1]].float()))
        self.assertIsNone(owner._g524_pending)
        owner._trial_link.assert_called_once()
        step = owner._g2_step
        step.check_commit()
        self.assertIs(step.record["kv_checked"], audit)
        self.assertEqual(step.record["calls"], 2 + 4 * owner._cfg.layers)
        self.assertEqual(g5.read(self.folder, "warm")["request"], "prime")
        self.assertEqual(g5.read(self.folder, "entry")["g512"]["prefix_phase"], phase)
        for name in ["open", "warm", *[f"{k}-{h._device}" for h in helpers for k in ("join", "warm", "helper")]]:
            self.assertEqual(g5.read(self.folder, name)["prefix_phase"], phase)
        timing, warm = step.record["g516"], step.record["g512"]
        self.assertEqual(warm["prefix_phase"], phase)
        self.assertLess(warm["warm_start_ns"], warm["warm_end_ns"])
        self.assertLess(warm["warm_end_ns"], timing["mixed_start_ns"])
        if phase == "append":
            self.assertLess(timing["worker_entry_ns"], warm["warm_start_ns"])
        else:
            self.assertLess(warm["warm_end_ns"], timing["worker_entry_ns"])

    def test_long_experiment_append_timed(self):
        self.exercise("append", False, "g525")

    def test_long_experiment_prime_audit(self):
        self.exercise("prime", True, "g525")

    def test_append_timed(self):
        self.exercise("append", False)

    def test_append_audit(self):
        self.exercise("append", True)

    def test_prime_audit(self):
        self.exercise("prime", True)

    def test_native_records_phase_without_transfer(self):
        owner = test_g513_worker.TestPrefixControl.workers(self, 1, "native")[0]
        owner._spec.update(g513=False, g524=True)
        owner._trials[0].update(prefix_phase="native", prefix_method="native")
        owner._hot_options = lambda: dict(hot_method="native", poll_ms=0)
        owner._trial_link = Mock()
        with patch.object(self.g5, "owner_state", self.mod.owner_state):
            self.prime(owner)
        owner._trial_link.assert_not_called()
        self.assertEqual(self.g5.read(self.folder, "warm")["prefix_phase"], "native")
        self.assertEqual(owner._g511_warm["prefix_phase"], "native")
        self.assertFalse(any(owner._g511_warm["prefix"].values()))

    def test_admission_rejected_before_open(self):
        owner = self.tiny_group("append", False)[0]
        self.prime(owner)
        self.output.scheduled_new_reqs[0].num_computed_tokens -= CFG.block
        with self.assertRaisesRegex(ValueError, "armed"):
            self.append(owner)
        owner._trial_link.assert_not_called()
        self.assertFalse((self.folder / "open.json").exists())

    def test_page_change_rejected_before_open(self):
        owner = self.tiny_group("append", False)[0]
        self.prime(owner)
        owner._g2_prefix[-1] = 6
        with self.assertRaisesRegex(ValueError, "pages were replaced"):
            self.append(owner)
        owner._trial_link.assert_not_called()
        self.assertFalse((self.folder / "open.json").exists())
        self.assertFalse((self.folder / "entry.json").exists())

    def test_mismatched_phase_in_open_and_join(self):
        owner, helper, *_ = self.tiny_group("append", False)
        opened = dict(route=self.g5.details(owner._route), **owner._prefix_options(), **owner._hot_options())
        self.g5.save(self.folder / "open.json", dict(opened, prefix_phase="prime"))
        with self.assertRaisesRegex(ValueError, "Owner opened"):
            helper._help("wake")
        helper._trial_link.assert_not_called()
        name = f"join-{helper._device}"
        join = self.g5.read(self.folder, name)
        self.g5.save(self.folder / f"{name}.json", dict(join, prefix_phase="prime"))
        self.prime(owner)
        with self.assertRaisesRegex(ValueError, "Unexpected helper"):
            self.append(owner)
        owner._trial_link.assert_not_called()
