# SPDX-License-Identifier: Apache-2.0
"""Exercise physical AllGather order, buffer ownership and the previous CPU model oracle."""

from __future__ import annotations

import ctypes
import hashlib
import sys
import unittest
from threading import Barrier
from types import SimpleNamespace as NS
from unittest.mock import patch
from weakref import ref

import g517_link
import test_g5_execution as execution
import torch
from g5_link import _GroupWire, _LogicalComm
from g515_link import HotTransfer
from test_g2_layout import CFG


class TestGather(unittest.TestCase):
    def setUp(self):
        self.events = []
        self.pending = None
        self.stream = NS(synchronize=self.drain)
        self.ids = torch.arange(2 * CFG.half)
        for context in (
            patch.object(torch, "npu", NS(current_stream=lambda: self.stream), create=True),
            patch.object(g517_link, "_bind", return_value=self.submit),
        ):
            context.start()
            self.addCleanup(context.stop)

    def submit(self, send, recv, stream):
        self.assertIs(stream, self.stream)
        self.assertTrue(send.is_contiguous() and recv.is_contiguous())
        self.events.append("gather")
        self.pending = ref(send), ref(recv)

    def drain(self):
        self.events.append("sync")
        if self.pending:
            send, recv = (tensor() for tensor in self.pending)
            self.assertIsNotNone(send)
            self.assertIsNotNone(recv)
            for rank, slot in enumerate(recv.unbind(0)):
                slot.fill_(rank)
            self.assertTrue(torch.equal(send, recv[self.owner]))
            self.pending = None

    def channel(self, width, owner, audit):
        self.events.clear()
        tokens = len(self.ids)
        route = execution.engine("groups").FixedGroups(range(8), {tokens: width}, CFG.block).route(owner, tokens)
        self.owner = route.members.index(owner)
        comm = NS(
            device=torch.device("cpu"),
            broadcast=lambda tensor, src, stream: self.events.append(src),
            rank=self.owner,
            world_size=width,
        )
        wire = _GroupWire(_LogicalComm(comm, route, owner), CFG, width)
        wire.warm.calls = len(wire.warm.wire)
        wire.configure_hot("gather", audit=audit)
        wire.hot(0, self.ids.shape, self.ids)
        # Non-contiguous local KV must be kept alive as a contiguous temporary.
        self.payload = torch.full((*CFG.shape(route.shard), 2), self.owner, dtype=torch.bfloat16)[..., 0]
        return wire.hot

    def test_rotated_views_fences_and_traffic_without_cpu_readback(self):
        with patch.object(torch.Tensor, "cpu", side_effect=AssertionError("Timed gather readback")):
            for width in (2, 4):
                for owner in range(4, 8):
                    with self.subTest(width=width, owner=owner):
                        channel = self.channel(width, owner, False)
                        roots = [(self.owner + i) % width for i in range(width)]
                        for index in range(CFG.layers):
                            parts = channel.exchange_layer(index, 0, self.payload)
                            for src, part in zip(roots, parts):
                                self.assertTrue(torch.all(part == src))
                                self.assertEqual(part.storage_offset(), src * self.payload.numel())
                        channel(width - 1, (1, CFG.hidden))
                        stats = channel.receipt()
                        self.assertNotIn("gathered_sha256", stats)
                        self.assertEqual((stats["kv_calls"], stats["kv_syncs"]), (CFG.layers, 2 * CFG.layers))
                        self.assertEqual(channel.calls, 2 + width * CFG.layers)
                        size = self.payload.numel() * self.payload.element_size() * CFG.layers
                        self.assertEqual(channel.tx_bytes, size + 8 * len(self.ids))
                        self.assertEqual(channel.rx_bytes, (width - 1) * size + 2 * CFG.hidden)
                        for i, event in enumerate([roots[0], *(["gather"] * CFG.layers), roots[-1]]):
                            self.assertEqual(self.events[3 * i : 3 * i + 3], ["sync", event, "sync"])

    def test_failed_submission_drains_and_prevents_reuse(self):
        def fail(send, recv, stream):
            self.submit(send, recv, stream)
            raise RuntimeError("HCCL error")

        with patch.object(g517_link, "_bind", return_value=fail):
            channel = self.channel(4, 6, False)
        with self.assertRaisesRegex(RuntimeError, "HCCL error"):
            channel.exchange_layer(0, 0, self.payload)
        self.assertIsNone(self.pending)
        self.assertEqual(self.events[-3:], ["sync", "gather", "sync"])
        self.assertEqual(channel.calls, 1)
        with self.assertRaises(RuntimeError):
            channel.receipt()
        with self.assertRaises(ValueError):
            channel.exchange_layer(0, 0, self.payload)

    def test_digest_in_logical_order_and_bitwise_self_check(self):
        channel = self.channel(4, 7, True)
        expected = hashlib.sha256()
        for index in range(CFG.layers):
            channel.exchange_layer(index, 0, self.payload)
            for root in (3, 0, 1, 2):
                expected.update(torch.full_like(self.payload, root).contiguous().view(torch.int16).numpy())
        channel(3, (1, CFG.hidden))
        self.assertEqual(channel.receipt()["gathered_sha256"], expected.hexdigest())
        channel = self.channel(2, 4, True)
        self.payload.fill_(-0.0)
        with self.assertRaisesRegex(RuntimeError, "local KV shard"):
            channel.exchange_layer(0, 0, self.payload)

    def test_original_owner_and_helper_attention_and_cache(self):
        original = execution.cpu_wires

        def build(route, cfg):
            wires = original(route, cfg)
            barrier = Barrier(route.width, timeout=5)
            inputs = [None] * route.width

            def bind(comm):
                def gather(send, recv, stream):
                    inputs[comm.rank] = send
                    barrier.wait()
                    torch.stack(inputs, out=recv)
                    barrier.wait()

                return gather

            with patch.object(g517_link, "_bind", side_effect=bind):
                for wire in wires:
                    logical = wire._hot.comm
                    logical.comm.rank = logical.roots[logical.rank]
                    logical.comm.world_size = route.width
                    wire._hot = HotTransfer(wire._hot, cfg, route.width, "gather", audit=True)
                    channels.append(wire._hot)
            return wires

        for width in (2, 4, 8):
            channels = []
            with self.subTest(width=width), patch.object(execution, "cpu_wires", build):
                case = execution.GroupForwardTest()
                try:
                    case.setUp()
                    case.run_group(width)
                finally:
                    case.doCleanups()
                self.assertEqual(len(channels), width)
                self.assertEqual(len({ch.receipt()["gathered_sha256"] for ch in channels}), 1)


class TestBinding(unittest.TestCase):
    def test_cann_order_count_and_errors(self):
        pointer = ctypes.c_void_p
        wrapper = NS(
            aclrtStream_t=pointer,
            buffer_type=pointer,
            hcclComm_t=pointer,
            hcclDataType_t=ctypes.c_int,
            hcclDataTypeEnum=NS(from_torch=lambda dtype: {torch.bfloat16: 11}[dtype]),
            hcclResult_t=ctypes.c_int,
        )
        send = torch.arange(12, dtype=torch.bfloat16)
        recv = torch.empty((4, 12), dtype=send.dtype)
        stream = NS(npu_stream=0x123456789)

        def gather(src, dest, count, dtype, handle, queue):
            self.assertEqual((src.value, dest.value), (send.data_ptr(), recv.data_ptr()))
            self.assertEqual((count, dtype, handle.value, queue.value), (12, 11, 0x123456780, stream.npu_stream))
            return 13

        def check(code):
            if code:
                raise RuntimeError(f"HCCL failed with {code}")

        hccl = NS(lib={}, HCCL_CHECK=check)
        comm = NS(available=True, disabled=False, hccl=hccl, comm=pointer(0x123456780))
        module = "vllm_ascend.distributed.device_communicators.pyhccl_wrapper"
        with patch.dict(sys.modules, {module: wrapper}):
            wrapper.HCCLLibrary = lambda: hccl
            with self.assertRaisesRegex(RuntimeError, "requires HcclAllGather"):
                g517_link.preflight()
            with self.assertRaisesRegex(RuntimeError, "requires HcclAllGather"):
                g517_link._bind(comm)
            hccl.lib["HcclAllGather"] = gather
            g517_link.preflight()
            submit = g517_link._bind(comm)
        self.assertEqual(gather.argtypes, [pointer, pointer, ctypes.c_uint64, ctypes.c_int, pointer, pointer])
        self.assertIs(gather.restype, ctypes.c_int)
        with self.assertRaisesRegex(RuntimeError, "HCCL failed with 13"):
            submit(send, recv, stream)
        comm.available = False
        with self.assertRaisesRegex(RuntimeError, "Inactive"):
            submit(send, recv, stream)
