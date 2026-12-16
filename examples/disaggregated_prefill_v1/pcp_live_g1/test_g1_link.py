# SPDX-License-Identifier: Apache-2.0
"""Check the fixed G1 transport contract without allocating full-size KV buffers."""

import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from g1_link import Transfer, link


class TestG1Link(unittest.TestCase):
    def setUp(self):
        try:
            import torch
        except ImportError as exc:
            self.skipTest(str(exc))
        self.torch = torch
        self.device = torch.device("meta")
        self.stream = SimpleNamespace(synchronize=lambda: None)
        npu = SimpleNamespace(current_stream=lambda: self.stream, current_device=lambda: 0)
        ctx = patch.object(torch, "npu", npu, create=True)
        ctx.start()
        self.addCleanup(ctx.stop)

    def test_both_endpoints_send_the_same_sequence(self):
        torch = self.torch
        messages = []
        endpoints = []
        for rank in (0, 1):
            messages.append([])

            def broadcast(tensor, src, stream):
                self.assertTrue(tensor.is_contiguous())
                messages[-1].append((src, tensor.shape, tensor.dtype))

            send = Transfer(SimpleNamespace(rank=rank, device=self.device, broadcast=broadcast))
            endpoints.append(send)

            def step(src, shape, dtype=torch.bfloat16, rank=rank, send=send):
                data = torch.empty(shape, dtype=dtype, device=self.device) if rank == src else None
                return send(src, shape, data)

            self.assertEqual(step(0, (2048,), torch.int64).dtype, torch.int64)
            for _ in range(28):
                step(0, (2, 10240, 8, 128))
                step(1, (2, 2048, 8, 128))
            step(1, (1, 2048))
        self.assertEqual(messages[0], messages[1])
        d, h = endpoints
        self.assertEqual((d.tx_bytes, d.rx_bytes), (1120 * 2**20 + 16384, 224 * 2**20 + 4096))
        self.assertEqual((d.tx_bytes, d.rx_bytes), (h.rx_bytes, h.tx_bytes))
        self.assertEqual((d.calls, h.calls), (58, 58))

    def test_reject_invalid_frames_and_close_truncated_link(self):
        closed = []
        comm = SimpleNamespace(
            rank=0, world_size=2, device=self.device, available=True, disabled=False, close=lambda: closed.append(True)
        )
        fakes = {
            "vllm.distributed.utils": SimpleNamespace(StatelessProcessGroup=SimpleNamespace(create=lambda **_: None)),
            "vllm_ascend.distributed.device_communicators.pyhccl": SimpleNamespace(
                PyHcclCommunicator=lambda *args, **kwargs: comm
            ),
        }
        with (
            patch.dict(sys.modules, fakes),
            patch.object(self.torch, "device", return_value=self.device),
            self.assertRaisesRegex(RuntimeError, "Incomplete G1"),
            link(0, 29587) as transfer,
        ):
            with self.assertRaisesRegex(ValueError, "Out-of-order"):
                transfer(1, (1, 2048))
            with self.assertRaisesRegex(ValueError, "requires"):
                transfer(0, (2048,), self.torch.zeros(2048, dtype=self.torch.bfloat16))
            self.assertEqual(transfer.calls, 0)
        self.assertEqual(closed, [True])


if __name__ == "__main__":
    unittest.main()
