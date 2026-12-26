# SPDX-License-Identifier: Apache-2.0
"""CPU checks of G5.30 timing on the real group layer and synchronous AllGather path."""

import unittest
from types import SimpleNamespace as NS
from unittest.mock import patch

import g517_link
import torch
from g1_split import Layout
from g2_bootstrap import engine
from g5_link import _GroupWire
from g515_link import HotTransfer
from g530_plan import DEVICE_STAGES
from g530_probe import profile

GROUP = engine("group_execution")
CFG = Layout(prefix=4, half=4, block=2, kv_heads=1, dim=4, hidden=4)


class _Projection:
    def forward(self, value, *, scale):
        return value * scale


def _block():
    return NS(
        self_attn=NS(qkv_proj=_Projection(), o_proj=_Projection()),
        mlp=NS(gate_up_proj=_Projection(), down_proj=_Projection()),
    )


class TestG530Probe(unittest.TestCase):
    def setUp(self):
        self.blocks = [_block() for _ in range(CFG.layers)]
        self.model = NS(model=NS(layers=self.blocks))
        self.stream = NS(syncs=0, synchronize=self._sync)
        self.events = []
        self.reads = self.records = 0
        for context in (
            patch.object(torch, "npu", NS(Event=self._event, current_stream=lambda: self.stream), create=True),
            patch.object(g517_link, "_bind", return_value=lambda send, recv, stream: recv.copy_(send)),
        ):
            context.start()
            self.addCleanup(context.stop)

    def _sync(self):
        self.stream.syncs += 1

    def _event(self, *, enable_timing):
        self.assertTrue(enable_timing)
        self.assertEqual(self.records, 0)
        event = NS()

        def record():
            self.assertFalse(hasattr(event, "tick"))
            event.tick = self.records
            self.records += 1

        def elapsed(other):
            # Exactly two original fences per collective, including IDs and final hidden state.
            self.assertEqual(self.stream.syncs, 60)
            self.assertEqual(other.tick, event.tick + 1)
            self.reads += 1
            return event.tick / 2 + 0.5

        event.record, event.elapsed_time = record, elapsed
        self.events.append(event)
        return event

    def _step(self, rank):
        device = torch.device("cpu")
        logical = NS(
            rank=rank,
            device=device,
            roots=tuple(range(4)),
            comm=NS(device=device, rank=rank, world_size=4),
            broadcast=lambda tensor, src, stream: tensor.zero_(),
        )
        transfer = HotTransfer(_GroupWire(logical, CFG, 4)._hot, CFG, 4, "gather")

        def attention(q, *args):
            return q.flatten(1)

        if rank:
            history = [torch.zeros(CFG.shape(CFG.prefix), dtype=torch.bfloat16) for _ in self.blocks]
            return GROUP._HelperForward(transfer, CFG, 4, rank, history, attention, retain=True)
        layout = NS(table=torch.zeros((2, 6)), lengths=[3, CFG.end], slots=[])
        return GROUP.GroupForward(layout, transfer, CFG, 4, attention)

    def _run(self, step):
        ids = torch.arange(8) if not step.rank else None
        step.transfer(0, (8,), ids)
        layer = NS(impl=NS(scale=1, do_kv_cache_update=lambda *args: None), kv_cache=())
        value = torch.ones((step.rows, CFG.hidden), dtype=torch.bfloat16)
        for i, block in enumerate(self.blocks):
            q = block.self_attn.qkv_proj.forward(value, scale=2)
            out = step._layer(i, layer, q, q, q)
            out = block.self_attn.o_proj.forward(out, scale=1)
            out = block.mlp.gate_up_proj.forward(out, scale=1)
            out = block.mlp.down_proj.forward(out, scale=0.5)
            self.assertTrue(torch.equal(value, out))
        step._finish(value)

    def _check_step(self, rank, layers):
        step = self._step(rank)
        original = step.attention
        with profile(self.model, step.transfer, layers) as timer:
            self.assertEqual(len(self.events), 12 * len(layers))
            timer.wrap_step(step)
            self._run(step)
            with self.assertRaisesRegex(ValueError, "Incomplete"):
                timer.receipt()
        self.assertIs(step.attention, original)
        self.assertNotIn("_cache", vars(step))
        self.assertNotIn("exchange_layer", vars(step.transfer))
        self.assertNotIn("_g530_fences", vars(step.transfer))
        self.assertEqual(self.reads, 0)
        result = timer.receipt()
        self.assertEqual(result["layers"], layers)
        self.assertEqual(result["kv_calls"], step.transfer.receipt()["kv_calls"])
        self.assertGreaterEqual(result["kv_outer_ms"], result["kv_pre_sync_ms"])
        self.assertGreaterEqual(result["kv_pre_sync_ms"], 0)
        self.assertEqual(self.records, 12 * len(layers))
        self.assertEqual(tuple(result["device_ms"]), DEVICE_STAGES)
        for offset, field in enumerate(("qkv", "cache", "attention", "o", "gate_up", "down")):
            expected = [6 * sorted(layers).index(i) + offset + 0.5 for i in layers]
            self.assertEqual(result["device_ms"][field], expected)

    def test_owner_preserves_requested_order(self):
        self._check_step(0, [27, 10, 0, 17])

    def test_helper_retains_cache_without_extra_syncs(self):
        self._check_step(3, [1, 8, 14, 19, 26])

    def test_exception_restores_instance_and_class_bindings(self):
        step = self._step(0)
        projection = self.blocks[0].self_attn.qkv_proj

        def fail(*args):
            raise RuntimeError("interrupted")

        projection.forward = fail
        with (
            self.assertRaisesRegex(RuntimeError, "interrupted"),
            profile(self.model, step.transfer, [0, 1, 2, 3]) as timer,
        ):
            timer.wrap_step(step)
            projection.forward(0)
        self.assertIs(projection.forward, fail)
        self.assertNotIn("forward", vars(self.blocks[0].mlp.down_proj))
        self.assertNotIn("_cache", vars(step))
        self.assertNotIn("exchange_layer", vars(step.transfer))
        self.assertNotIn("_g530_fences", vars(step.transfer))
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            timer.receipt()

    def test_missing_fence_or_out_of_order_execution(self):
        step = self._step(0)
        layers = [1, 2, 3, 4]
        with self.assertRaisesRegex(ValueError, "operation order"), profile(self.model, step.transfer, layers):
            self.blocks[1].mlp.down_proj.forward(0, scale=1)
        with profile(self.model, step.transfer, layers) as timer:
            timer.wrap_step(step)
            self._run(step)
            step.transfer._g530_fences.pop()
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            timer.receipt()

    def test_invalid_layer_selection(self):
        step = self._step(0)
        for layers in ([1, 2, 3], [1, 2, 3, 28], [1, 2, 3, 3], [True, 2, 3, 4]):
            with (
                self.subTest(layers=layers),
                self.assertRaisesRegex(ValueError, "layers"),
                profile(self.model, step.transfer, layers),
            ):
                self.fail("Invalid layers entered the forward")
        self.assertEqual(self.events, [])
