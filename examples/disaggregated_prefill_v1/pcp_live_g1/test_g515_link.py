# SPDX-License-Identifier: Apache-2.0
"""CPU tests for G5.15 layer submission, including logical order and deferred data visibility."""

from __future__ import annotations

import unittest
from types import SimpleNamespace
from unittest.mock import patch
from weakref import ref

import test_g5_execution as execution
import torch
from g5_link import _GroupWire, _LogicalComm
from g515_link import HotTransfer
from test_g2_layout import CFG


class TestHotTransfer(unittest.TestCase):
    def setUp(self):
        self.stream = SimpleNamespace(synchronize=self.sync)
        self.events, self.pending = [], []
        self.fail = None
        npu = patch.object(torch, "npu", SimpleNamespace(current_stream=lambda: self.stream), create=True)
        npu.start()
        self.addCleanup(npu.stop)

    def sync(self):
        self.events.append("sync")
        for tensor, src in self.pending:
            self.assertIsNotNone(tensor(), "A broadcast buffer was released before synchronization")
            if src != self.owner:
                tensor().fill_(src)
        self.pending.clear()

    def broadcast(self, tensor, src, stream):
        self.assertIs(stream, self.stream)
        self.assertTrue(tensor.is_contiguous())
        self.events.append(src)
        self.pending.append((ref(tensor), src))
        if src == self.fail:
            raise RuntimeError("interrupted layer")

    def channel(self, width, method):
        self.events.clear()
        tokens = 2 * CFG.half
        route = execution.engine("groups").FixedGroups(range(8), {tokens: width}, CFG.block).route(7, tokens)
        comm = SimpleNamespace(device=torch.device("cpu"), broadcast=self.broadcast)
        logical = _LogicalComm(comm, route, route.owner)
        self.owner = logical.roots[0]
        self.ids = torch.arange(tokens)
        self.payload = torch.full((*CFG.shape(route.shard), 2), 12, dtype=torch.bfloat16)[..., 0]
        base = _GroupWire(logical, CFG, width)._hot
        return HotTransfer(base, CFG, width, method)

    def test_each_fence_and_physical_root_including_ids_and_hidden(self):
        for width in (2, 4):
            for method in ("serial", "layer"):
                with self.subTest(width=width, method=method):
                    channel = self.channel(width, method)
                    roots = channel.comm.roots
                    unit = (
                        [e for src in roots for e in ("sync", src, "sync")]
                        if method == "serial"
                        else ["sync", *roots, "sync"]
                    )
                    self.assertTrue(torch.equal(channel(0, self.ids.shape, self.ids), self.ids))
                    for index in range(CFG.layers):
                        parts = channel.exchange_layer(index, 0, self.payload)
                        self.assertTrue(torch.equal(parts[0], self.payload))
                        for src, part in zip(roots[1:], parts[1:]):
                            self.assertTrue(torch.all(part == src))
                    last = channel(width - 1, (1, CFG.hidden))
                    self.assertTrue(torch.all(last == roots[-1]))
                    self.assertEqual(
                        self.events, ["sync", roots[0], "sync", *unit * CFG.layers, "sync", roots[-1], "sync"]
                    )
                    size = self.payload.numel() * self.payload.element_size() * CFG.layers
                    self.assertEqual(channel.tx_bytes, size + 8 * self.ids.numel())
                    self.assertEqual(channel.rx_bytes, (width - 1) * size + 2 * CFG.hidden)
                    stats = channel.receipt()
                    self.assertEqual(stats["kv_calls"], width * CFG.layers)
                    self.assertEqual(stats["kv_syncs"], self.events.count("sync") - 4)
                    self.assertAlmostEqual(
                        sum(stats[f"{name}_exchange_ms"] for name in ("ids", "kv", "hidden")), channel.exchange_ms
                    )

    def test_guard_before_any_invalid_collective(self):
        channel = self.channel(4, "layer")
        with self.assertRaises(ValueError):
            channel.exchange_layer(0, 0, self.payload)
        channel(0, self.ids.shape, self.ids)
        for index, rank, payload in (
            (1, 0, self.payload),
            (0, 1, self.payload),
            (0, 0, self.payload.float()),
            (0, 0, self.payload[:1]),
        ):
            with self.subTest(index=index, rank=rank, shape=payload.shape), self.assertRaises(ValueError):
                channel.exchange_layer(index, rank, payload)
        with self.assertRaises(ValueError):
            channel(3, (1, CFG.hidden))
        channel.wire[4] = channel.wire[3]
        with self.assertRaises(ValueError):
            channel.exchange_layer(0, 0, self.payload)
        self.assertEqual(self.events, ["sync", self.owner, "sync"])

    def test_partial_layer_submission_drains_before_abort(self):
        for method in ("serial", "layer"):
            with self.subTest(method=method):
                channel = self.channel(4, method)
                channel(0, self.ids.shape, self.ids)
                self.fail = channel.comm.roots[2]
                with self.assertRaisesRegex(RuntimeError, "interrupted layer"):
                    channel.exchange_layer(0, 0, self.payload)
                self.assertEqual(self.events[-2:], [self.fail, "sync"])
                self.assertFalse(self.pending)
                self.assertEqual(channel.calls, 1 if method == "layer" else 3)
                with self.assertRaises(RuntimeError):
                    channel.receipt()
                with self.assertRaises(ValueError):
                    channel.exchange_layer(0, 0, self.payload)

    def test_owner_and_helpers_against_unsplit_model(self):
        original = execution.cpu_wires
        for width in (2, 4):
            for method in ("serial", "layer"):
                channels = []

                def build(route, cfg, method=method, channels=channels):
                    wires = original(route, cfg)
                    for wire in wires:
                        wire._hot = HotTransfer(wire._hot, cfg, route.width, method)
                        channels.append(wire._hot)
                    return wires

                with self.subTest(width=width, method=method), patch.object(execution, "cpu_wires", build):
                    case = execution.GroupForwardTest()
                    try:
                        case.setUp()
                        case.run_group(width)
                    finally:
                        case.doCleanups()
                    self.assertEqual(len(channels), width)
                    for channel in channels:
                        self.assertEqual(channel.receipt()["layers"], CFG.layers)
