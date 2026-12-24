# SPDX-License-Identifier: Apache-2.0
"""Check protocol selection and a two-worker AllGather audit without NPU hardware."""

import importlib
import sys
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from copy import deepcopy
from dataclasses import replace
from queue import Queue
from types import SimpleNamespace
from unittest.mock import Mock, patch

import g5_plan
import launch_g5
import test_g513_worker
import torch
from test_g2_layout import CFG
from test_g2_worker import WorkerFixture
from test_g5_execution import cpu_wires
from test_launch_g1 import SHADOW


class TestG517Worker(WorkerFixture):
    def setUp(self):
        super().setUp()
        self.g5 = importlib.import_module("g5_worker")
        args = ["--g517", "--dry-run", "--exp-dir", str(SHADOW), "--model", "/local/qwen", "--out", str(self.folder)]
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

    def test_protocol_and_audit_for_every_slot(self):
        methods = dict(
            native1="native",
            native2="native",
            layer1="layer",
            layer2="layer",
            gather1="gather",
            gather2="gather",
            audit="gather",
            drain="gather",
        )
        self.assertEqual({t["slot"] for t in self.sequence}, set(methods))
        for trial in self.sequence:
            slot = trial["slot"]
            method = methods[slot]
            native = method == "native"
            audit = slot in ("audit", "drain")
            worker = self.worker_for(trial)
            with self.subTest(index=trial["index"], slot=slot):
                hot, prefix = worker._hot_options(), worker._prefix_options()
                self.assertEqual(hot, dict(hot_method=method, poll_ms=0 if native else 1))
                self.assertEqual(prefix, dict(prefix_method="native" if native else "packed", prefix_audit=audit))
                self.assertEqual(worker._route.width, 1 if native else trial["suffix"] // 1024)
                if not native:
                    wire = Mock()
                    worker._configure_hot(wire, hot, prefix)
                    if method == "gather":
                        wire.configure_hot.assert_called_once_with("gather", audit=audit)
                    else:
                        wire.configure_hot.assert_called_once_with("layer")

    def test_reject_mislabeled_collectives(self):
        for slot, changed in (
            ("native1", dict(hot_method="gather", poll_ms=1)),
            ("layer1", dict(hot_method="gather")),
            ("layer2", dict(slot="pcp2")),
            ("gather1", dict(hot_method="layer")),
            ("gather2", dict(slot="native1", hot_method="native", poll_ms=0)),
            ("gather2", dict(prefix_method="indexed")),
            ("gather1", dict(poll_ms=True)),
            ("gather1", dict(prefix_audit=True, check="batched")),
            ("audit", dict(hot_method="layer")),
            ("drain", dict(check="no_readback")),
        ):
            trial = next(t for t in self.sequence if t["slot"] == slot)
            worker = self.worker_for(dict(trial, **changed))
            with self.subTest(slot=slot, changed=changed), self.assertRaises(ValueError):
                worker._hot_options()
                worker._prefix_options()

    def test_previous_audits_still_use_layer_broadcasts(self):
        trial = next(t for t in self.sequence if t["slot"] == "audit")
        for previous in ("g515", "g516"):
            worker = self.worker_for(dict(trial, hot_method="layer"))
            worker._spec = {previous: True}
            wire = Mock()
            worker._configure_hot(wire, worker._hot_options(), worker._prefix_options())
            wire.configure_hot.assert_called_once_with("layer")
            worker._trials[0] = trial
            with self.assertRaises(ValueError):
                worker._hot_options()

    def test_owner_and_helper_audit_same_shards(self):
        g5 = self.g5
        owner, helper = test_g513_worker.TestPrefixControl.workers(self, 2, "batched")
        owner._spec.update(g513=False, g517=True)
        owner._trials[0].update(slot="audit", hot_method="gather", poll_ms=1, prefix_method="packed")
        cfg = replace(CFG, layers=4)
        self.model.model.layers.extend(deepcopy(self.model.model.layers))
        pages = self.layout.pages[: cfg.prefix // cfg.block]
        route = owner._route
        wires = cpu_wires(route, cfg)
        for worker, wire in zip((owner, helper), wires):
            worker._cfg = cfg
            worker._trial_link = lambda wire=wire: nullcontext(wire)
            wire.lifecycle = dict(reused=True)
            comm = wire.warm.comm.comm
            comm.rank, comm.world_size = route.members.index(worker._device), route.width

        # The owner is physical rank 1. The two queues emulate HCCL's physical rank ordering.
        queues = [Queue(), Queue()]

        def bind(comm):
            def submit(send, recv, stream):
                rank = comm.rank
                queues[rank].put(send.clone())
                recv[rank].copy_(send)
                recv[1 - rank].copy_(queues[1 - rank].get(timeout=3))

            return submit

        ids = torch.arange(route.shard)

        def exchange(channel, rank):
            channel(0, (route.tokens,), ids.repeat(2) if rank == 0 else None)
            for i in range(cfg.layers):
                shard = torch.full(cfg.shape(route.shard), 2 * i + rank, dtype=torch.bfloat16)
                parts = channel.exchange_layer(i, rank, shard)
                self.assertEqual([p.flatten()[0].item() for p in parts], [2 * i, 2 * i + 1])
            shape = (1, cfg.hidden)
            channel(1, shape, torch.ones(shape, dtype=torch.bfloat16) if rank == 1 else None)

        def forward(model, hot, cfg, size, rank, prefixes, rotary):
            exchange(hot, rank)
            return ids, [route.shard] * cfg.layers

        with (
            patch.object(torch, "npu", SimpleNamespace(current_stream=lambda: Mock()), create=True),
            patch.object(g5.layout_checks, "check_prime", return_value=pages),
            patch.object(g5, "owner_state", lambda w, model: dict(visible=str(w._device), model=model)),
            patch.object(g5, "projections", return_value=nullcontext(dict(g59_arm="n6144", g55={}))),
            patch.object(g5.execution, "helper_forward", forward),
            patch("g517_link._bind", bind),
            ThreadPoolExecutor(max_workers=1) as pool,
        ):
            task = pool.submit(helper._help, "wake")
            g5.wait_record(self.folder, f"join-{helper._device}", 3)
            owner._warm(self.folder, self.plan, self.model, "prime", None)
            entry = dict(
                route=g5.details(route), mode="C", request="append", shard_hashes=[g5.digest(ids.tolist())] * 2
            )
            g5.save(self.folder / "entry.json", entry)
            exchange(owner._g2_channel, 0)
            owner._wire.finish()
            task.result(timeout=4)
        left = owner._g2_channel.receipt()
        right = g5.read(self.folder, f"helper-{helper._device}")["g515"]
        self.assertEqual(left["gathered_sha256"], right["gathered_sha256"])
        for record in (left, right):
            self.assertEqual(
                (record["method"], record["kv_calls"], record["kv_syncs"]), ("gather", cfg.layers, 2 * cfg.layers)
            )
