# SPDX-License-Identifier: Apache-2.0
"""Exercise the G5.13 owner and helper prefix handoff through the real wire on CPU."""

import importlib
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, nullcontext
from copy import deepcopy
from dataclasses import replace
from types import SimpleNamespace as NS
from unittest.mock import patch

import torch
from g1_split import gather
from g2_bootstrap import engine
from test_g2_layout import CFG
from test_g2_worker import WorkerFixture
from test_g5_execution import cpu_wires


class TestPrefixControl(WorkerFixture):
    def setUp(self):
        super().setUp()
        self.g5 = importlib.import_module("g5_worker")
        self.pages = self.layout.pages[: CFG.prefix // CFG.block]
        self.expected = [gather(layer.kv_cache, self.pages) for layer in self.layers]
        enter = self.stack.enter_context
        enter(patch.object(self.g5.layout_checks, "check_prime", return_value=self.pages))
        enter(patch.object(self.g5, "owner_state", lambda w, model: dict(visible=str(w._device), model=model)))
        enter(patch.object(torch, "npu", NS(current_stream=lambda: NS(synchronize=lambda: None)), create=True))

    def workers(self, width, check):
        g5 = self.g5
        route = engine("groups").FixedGroups(range(8), {8: width}, CFG.block).route(7, 8)
        trial = dict(index=0, check=check, prefix_audit=check in ("batched", "drain"))
        spec = dict(g513=True, nonce="g513", timeout=3)
        workers = []
        for rank, device in enumerate(route.order):
            worker = g5.G5Worker()
            worker._cfg, worker._route, worker._rank, worker._device = CFG, route, rank, device
            worker._g2_stack = self.stack.enter_context(ExitStack())
            worker._g2_folder, worker._g2_plan = self.folder, self.plan
            worker._spec = worker._active_spec = spec
            worker._trials, worker._index = [trial], 0
            worker._wake_digest = g5.digest(g5.wake_prompt(g5.wake_id(spec, trial, device)))
            worker.vllm_config = NS()
            worker.model_runner = NS(get_model=lambda: self.model)
            workers.append(worker)
        self.assertTrue(g5._retrieval(spec) and g5._link_experiment(spec) and g5._readback_control(spec))
        return workers

    def test_local_avoids_prefix_gather_and_copy(self):
        owner = self.workers(1, "native")[0]
        with (
            patch("g1_split.gather", side_effect=AssertionError("Native prefix gather")),
            patch.object(torch.Tensor, "cpu", side_effect=AssertionError("Native prefix copy")),
        ):
            owner._warm(self.folder, self.plan, self.model, "prime", None)
        receipt = self.g5.read(self.folder, "warm")
        self.assertIs(receipt["prefix_audit"], False)
        self.assertIsNone(receipt["prefix_sha256"])
        self.assertTrue(torch.equal(owner._g2_prefix, self.pages))
        self.assertEqual(
            owner._g511_warm["prefix"],
            dict(prefix_gather_ms=0.0, prefix_broadcast_ms=0.0, prefix_hash_ms=0.0, prefix_ack_ms=0.0),
        )

    def exercise(self, width, check, method=None, slot=None, *, loaded=False):
        g5 = self.g5
        owner, *helpers = self.workers(width, check)
        route = owner._route
        audit = check in ("batched", "drain")
        config = CFG
        if method:
            owner._spec.update(g513=False, g514=True)
            owner._trials[0].update(prefix_method=method, slot="audit" if audit else method)
            config = replace(CFG, layers=4)
            self.model.model.layers.extend(deepcopy(self.model.model.layers))
            self.layers = g5.attention_layers(self.model, config)
            self.expected = [gather(layer.kv_cache, self.pages) for layer in self.layers]
        settings = {}
        if slot:
            from g514_plan import hot_settings

            settings = hot_settings(slot)
            owner._spec.update(g514=False, g515=True)
            owner._trials[0].update(slot=slot, **settings)
        wires = cpu_wires(route, config)
        ids = torch.arange(route.shard)
        for worker, wire in zip([owner, *helpers], wires):
            worker._cfg = config
            wire.lifecycle = dict(reused=True)
            worker._trial_link = lambda wire=wire: nullcontext(wire)
            if not slot:
                wire.finish = lambda: None

        def exchange(channel, rank):
            channel(0, (route.tokens,), ids.repeat(width) if rank == 0 else None)
            for index in range(config.layers):
                payload = torch.full(config.shape(route.shard), rank, dtype=torch.bfloat16)
                channel.exchange_layer(index, rank, payload)
            shape = (1, config.hidden)
            channel(width - 1, shape, torch.ones(shape, dtype=torch.bfloat16) if rank == width - 1 else None)

        def forward(model, hot, cfg, size, rank, prefixes, rotary):
            self.assertEqual((size, len(prefixes)), (width, config.layers))
            for src, received in zip(self.expected, prefixes):
                self.assertTrue(torch.equal(src, received))
            if slot:
                exchange(hot, rank)
            return ids, [route.shard] * config.layers

        evidence = dict(g59_arm="n6144", g55={})
        with (
            patch.object(g5, "projections", side_effect=lambda *args: nullcontext(evidence)),
            patch.object(g5.execution, "helper_forward", forward),
            ThreadPoolExecutor(max_workers=len(helpers)) as pool,
        ):
            with ExitStack() as guards:
                if not audit and method not in ("spans", "packed"):
                    guards.enter_context(patch.object(torch.Tensor, "cpu", side_effect=AssertionError("Prefix copy")))
                if loaded:
                    for worker in helpers:
                        worker._g540_probe = object()
                tasks = [pool.submit(worker._help, "wake") for worker in helpers]
                for device in route.order[1:]:
                    g5.wait_record(self.folder, f"join-{device}", 3)
                owner._warm(self.folder, self.plan, self.model, "prime", None)
            if loaded:
                # All three workers must be runnable before the owner publishes entry.json.
                for worker, task in zip(helpers, tasks):
                    task.result(timeout=4)
                    self.assertIsNotNone(worker._g540_pending)
                    self.assertFalse((self.folder / f"helper-{worker._device}.json").exists())
                tasks = [pool.submit(worker._resume_helper) for worker in helpers]
            entry = dict(
                route=g5.details(route), mode="C", request="append", shard_hashes=[g5.digest(ids.tolist())] * width
            )
            g5.save(self.folder / "entry.json", entry)
            if slot:
                exchange(owner._g2_channel, 0)
                owner._wire.finish()
            for task in tasks:
                task.result(timeout=4)
            if loaded:
                for worker in helpers:
                    self.assertIsNone(worker._g540_pending)
                    with self.assertRaisesRegex(ValueError, "missing early"):
                        worker._resume_helper()
        if slot:
            for device in route.order[1:]:
                peer = g5.read(self.folder, f"helper-{device}")
                self.assertEqual(peer["poll_ms"], settings["poll_ms"])
                for field in ("kv_syncs", "kv_calls", "method"):
                    self.assertEqual(peer["g515"][field], owner._g2_channel.receipt()[field])
        signature = g5.warm_owner(None, self.layers, self.pages, config) if audit else None
        for name in ["warm", *[f"{kind}-{d}" for d in route.order[1:] for kind in ("warm", "helper")]]:
            receipt = g5.read(self.folder, name)
            self.assertIs(receipt["prefix_audit"], audit)
            self.assertEqual(receipt["prefix_sha256"], signature)
            self.assertEqual(receipt.get("prefix_method"), method)
        calls = config.layers // 4 if method == "packed" else config.layers
        self.assertTrue(all(wire.warm.calls == calls + width - 1 for wire in wires))
        if method:
            stats = owner._g511_warm["transport"]
            self.assertEqual(stats["verified_layers"], config.layers if audit else 0)
            self.assertEqual(stats["data_bytes"], sum(t.numel() * t.element_size() for t in self.expected))
            self.assertEqual(stats["data_calls"], calls)
            for d in route.order[1:]:
                peer = g5.read(self.folder, f"warm-{d}")["transport"]
                self.assertEqual((peer["data_calls"], peer["data_bytes"]), (calls, stats["data_bytes"]))
        timing = owner._g511_warm["prefix"]
        for key in ("prefix_gather_ms", "prefix_broadcast_ms", "prefix_ack_ms"):
            self.assertGreater(timing[key], 0)
        self.assertEqual(timing["prefix_hash_ms"] > 0, audit)

    def test_layer_protocol_on_both_sides_of_handoff(self):
        self.exercise(4, "no_readback", "packed", "layer")

    def test_g540_helpers_release_wake_then_resume_with_retained_prefix(self):
        self.exercise(4, "no_readback", "packed", "layer", loaded=True)

    def test_poll_control_preserves_serial_protocol(self):
        self.exercise(2, "no_readback", "packed", "poll")

    def test_reject_mixed_exchange_modes_before_prefix(self):
        owner, helper = self.workers(2, "no_readback")
        owner._spec.update(g513=False, g515=True)
        owner._trials[0].update(prefix_method="packed", slot="layer", poll_ms=1, hot_method="layer")
        opened = dict(
            route=self.g5.details(owner._route),
            prefix_audit=False,
            prefix_method="packed",
            poll_ms=1,
            hot_method="serial",
        )
        self.g5.save(self.folder / "open.json", opened)
        with self.assertRaisesRegex(ValueError, "Owner opened"):
            helper._help("wake")
        owner._trials[0]["poll_ms"] = 10
        with self.assertRaisesRegex(ValueError, "polling"):
            owner._hot_options()

    def test_indexed_receipts(self):
        self.exercise(2, "no_readback", "indexed")

    def test_span_receipts(self):
        self.exercise(4, "no_readback", "spans")

    def test_packed_view_per_layer(self):
        self.exercise(4, "no_readback", "packed")

    def test_packed_audit_matches_indexed_digest(self):
        self.exercise(2, "batched", "packed")

    def test_pair_keeps_all_transfers_without_copies(self):
        self.exercise(2, "no_readback")

    def test_four_card_keeps_all_transfers_without_copies(self):
        self.exercise(4, "no_readback")

    def test_checked_path_retains_full_digest(self):
        self.exercise(4, "batched")

    def test_drain_retains_full_digest(self):
        self.exercise(2, "drain")

    def test_reject_disagreement_before_entering_group(self):
        owner, helper = self.workers(2, "no_readback")
        trial = owner._trials[0]
        for flag in (None, 0, True):
            trial["prefix_audit"] = flag
            with self.assertRaisesRegex(ValueError, "prefix audit plan"):
                owner._prefix_options()
        trial["prefix_audit"] = False
        self.g5.save(self.folder / "open.json", dict(route=self.g5.details(owner._route), prefix_audit=True))
        with self.assertRaisesRegex(ValueError, "prefix audit mode"):
            helper._help("wake")
        join = self.g5.read(self.folder, f"join-{helper._device}")
        self.g5.save(self.folder / f"join-{helper._device}.json", dict(join, prefix_audit=True))
        with self.assertRaisesRegex(ValueError, "Unexpected helper"):
            owner._warm(self.folder, self.plan, self.model, "prime", None)
