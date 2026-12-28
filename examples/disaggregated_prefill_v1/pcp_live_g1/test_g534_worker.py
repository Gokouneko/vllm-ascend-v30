# SPDX-License-Identifier: Apache-2.0
"""Use CPU broadcast queues for early preparation followed by an unsharded append."""

import importlib
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import g5_plan
import launch_g5
import test_g513_worker
import torch
from g510_link import ResidentGroups
from test_g2_layout import CFG
from test_g2_worker import WorkerFixture
from test_g5_execution import cpu_wires
from test_launch_g1 import SHADOW


class TestG534Worker(WorkerFixture):
    def setUp(self):
        super().setUp()
        self.g5 = importlib.import_module("g5_worker")

    def test_switching_between_local_prepared_and_pcp(self):
        root = self.folder.parent
        args = ["--g520", "--g531-trigger", "--g534-control"]
        args.extend(["--dry-run", "--exp-dir", str(SHADOW), "--model", "/local/qwen", "--out", str(self.folder)])
        with patch.object(sys, "path", sys.path[:]):
            spec = vars(launch_g5.parse(args))
        g5_plan.save(root / "plan.json", spec)
        workers = {d: self.g5.G5Worker() for d in spec["devices"]}
        pool = g5_plan.topology(spec)
        for trial in g5_plan.trials(spec):
            g5_plan.save(root / "current.json", dict(index=trial["index"]))
            local = g5_plan.resolve(pool, trial, trial["suffix"])
            prep = pool.route(trial["owner"], trial["suffix"]) if trial["prepare_only"] else None
            group = prep or local
            for device, worker in workers.items():
                with (
                    patch.object(Path, "cwd", return_value=root / f"d{device}"),
                    patch.dict(os.environ, ASCEND_RT_VISIBLE_DEVICES=str(device)),
                ):
                    self.assertEqual(worker._select(), device in group.members)
                self.assertEqual((worker._route, worker._prepare_route), (local, prep))
                if device in group.members:
                    self.assertEqual(worker._rank, group.rank(device))
                    self.assertEqual(worker._hot_options()["hot_method"], trial["hot_method"])
                    self.assertEqual(worker._prefix_options()["prefix_method"], trial["prefix_method"])
                    worker._g2_done = True

    def tiny_group(self):
        # Scale down to four layers, eight append rows and two background requests.
        g5 = self.g5
        workers = test_g513_worker.TestPrefixControl.workers(self, 4, "native")
        owner = workers[0]
        route = owner._route
        local = g5_plan.groups.FixedGroups(range(8), {}, CFG.block).route(route.owner, 8)
        cfg = replace(CFG, layers=4)
        self.model.model.layers.extend(deepcopy(self.model.model.layers))
        self.layers = g5.attention_layers(self.model, cfg)
        self.plan["mode"] = self.armed["mode"] = "B1"
        trial = owner._trials[0]
        trial.update(
            index=1,
            slot="warm1",
            prepare_only=True,
            variant="native",
            arm="native",
            mode="B1",
            prefix_method="native",
            port=self.plan["port"],
            warmup=False,
            operators=[],
            projections=[],
            gate_impl="original",
            pad_projections=False,
        )
        owner._spec.update(
            g513=False,
            g520=True,
            g531_trigger=True,
            g534_control=True,
            g59_trial=trial,
            background=2,
            linear_backend="original",
            pad_projections=False,
        )
        self.comms = []
        for worker, wire in zip(workers, cpu_wires(route, cfg)):
            worker._prepare_route, worker._route = route, local
            worker._cfg, worker._pool = cfg, None
            worker._g21_label = ""
            worker._g2_channel = worker._wire = None
            worker._hot_options = lambda: dict(hot_method="native", poll_ms=0)
            worker._wake_digest = g5.digest(g5.wake_prompt(g5.wake_id(worker._spec, trial, worker._device)))
            comm = wire.warm.comm.comm
            comm.rank, comm.world_size = route.members.index(worker._device), route.width
            comm.available, comm.disabled, comm.close = True, False, Mock()
            self.comms.append(comm)
            worker._g510_groups = ResidentGroups(worker._device)
            worker._g510_groups._idle[route.members] = (0, comm)
            self.addCleanup(worker._g510_groups.close)
        enter = self.stack.enter_context
        enter(patch.object(g5.layout_checks, "check_prime", return_value=self.layout.pages[: CFG.prefix // CFG.block]))
        enter(patch.object(torch, "npu", NS(current_stream=lambda: Mock()), create=True))
        enter(patch.object(g5, "resolve", return_value=local))
        enter(patch.object(g5, "owner_state", lambda w, m: dict(model=m, visible=str(w._device))))
        enter(patch.object(self.mod, "owner_state", g5.owner_state))
        enter(patch.object(g5.execution, "helper_forward", side_effect=AssertionError("Unexpected helper forward")))
        blocker = Mock(side_effect=AssertionError("Unexpected hot exchange"))
        enter(patch("g517_link._bind", return_value=blocker))
        self.side = self.folder / "prepare"
        self.side.mkdir()
        g5.save(self.folder / "armed.json", self.armed)
        return workers

    def exercise(self, abort):
        g5 = self.g5
        owner, *helpers = self.tiny_group()
        expected = self.oracle([layer.kv_cache.clone() for layer in self.layers])

        def native(ids, positions):
            for layer in self.model.model.layers:
                layer.self_attn.qkv_proj(expected)
            return expected

        def run():
            hidden = self.model(*self.output.inputs)
            return self.model.compute_logits(hidden[[0, 1, -1]])

        with ThreadPoolExecutor(max_workers=3) as pool:
            tasks = [pool.submit(h._help, "wake") for h in helpers]
            for h in helpers:
                g5.wait_record(self.side, f"join-{h._device}", 3)
            owner._warm(self.folder, self.plan, self.model, "prime", None)
            self.assertFalse(any(t.done() for t in tasks))
            self.assertIsNone(owner._g2_channel)
            self.assertIsNone(owner._wire)
            self.assertFalse((self.folder / "open.json").exists())
            self.assertEqual(g5.read(self.side, "warm")["prefix_method"], "packed")
            if abort:
                try:
                    raise ValueError("aborted before mixed entry")
                except ValueError:
                    owner._g2_root = self.folder
                    owner._abort(error="failed admission")
                for task in tasks:
                    with self.assertRaisesRegex(RuntimeError, "aborted"):
                        task.result(timeout=5)
                for comm in self.comms:
                    comm.close.assert_called_once()
                return
            with patch.object(self.model, "forward", native):
                logits = owner._mixed(run, self.output, self.folder, self.plan)
            for task in tasks:
                task.result(timeout=5)
        self.assertTrue(torch.equal(logits, 2 * expected[[0, 1, -1]].float()))
        req = NS(req_id="reuse", prompt_token_ids=self.prompt + [1, 2], num_computed_tokens=CFG.end)
        owner._reuse(owner._g2_step, req, CFG.block)
        local = g5.read(self.folder, "worker")
        self.assertEqual((local["mode"], local["width"], local["calls"], local["counts"]), ("B1", 1, 0, [10] * 4))
        self.assertNotIn("g510", local)
        self.assertNotIn("g515", local)
        prepared = g5.read(self.side, "worker")
        for rank, worker in enumerate([owner, *helpers]):
            row = g5.read(self.side, f"helper-{worker._device}") if rank else prepared
            self.assertEqual((row["rank"], row["warm_calls"], row["calls"]), (rank, 4, 0))
            self.assertEqual((row["prime_request"], row["request"]), ("prime", "append"))
            self.assertTrue(row["g510"]["reused"])
            self.assertFalse(row["g510"]["closed"])
            if rank:
                self.assertEqual(row["retained_layers"], 4)
                self.assertLess(row["wait_start_ns"], prepared["warm_end_ns"])
                self.assertGreater(row["entry_seen_ns"], local["g516"]["worker_entry_ns"])
            self.comms[rank].close.assert_not_called()
            self.assertIn(owner._prepare_route.members, worker._g510_groups._idle)

    def test_prefix_only_retains_kv_through_entry_without_exchange(self):
        self.exercise(False)

    def test_abort_before_entry_drops_all_borrowed_links(self):
        self.exercise(True)

    def test_unwarmed_group_rejected(self):
        owner = self.tiny_group()[0]
        owner._g510_groups.close()
        owner._g510_groups = ResidentGroups(owner._device)
        with self.assertRaisesRegex(ValueError, "existing communicator"), owner._trial_link():
            self.fail("Standby created a fresh group")

    def test_hot_traffic_prevents_link_reuse(self):
        owner = self.tiny_group()[0]
        with self.assertRaisesRegex(ValueError, "active"), owner._trial_link() as wire:
            wire.warm.calls = len(wire.warm.wire)
            wire.prefix_stats = dict(method="packed", data_calls=wire.warm.calls - 3)
            wire.standby_request = "append"
            wire.hot.calls = 1
        self.assertFalse(owner._g510_groups._idle)
        self.comms[0].close.assert_called_once()
