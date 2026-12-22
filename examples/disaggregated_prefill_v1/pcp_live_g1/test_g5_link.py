# SPDX-License-Identifier: Apache-2.0
"""CPU checks for fixed HCCL ranks, rotating shard order and complete G5 transfers."""

import sys
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from g2_bootstrap import engine
from g5_link import group_link


class TestG5Link(unittest.TestCase):
    def setUp(self):
        try:
            import torch
            from g1_split import Layout
        except ImportError as exc:
            self.skipTest(str(exc))
        self.torch = torch
        self.cfg = Layout(prefix=4, half=8, block=2, layers=2, kv_heads=1, dim=2, hidden=4)
        self.pages = torch.tensor([2, 1])
        self.layers = []
        self.prefixes = []
        for i in range(self.cfg.layers):
            kv = torch.arange(24, dtype=torch.bfloat16).view(2, 3, 2, 1, 2) + i
            self.layers.append(SimpleNamespace(kv_cache=kv.unbind()))
            self.prefixes.append(kv[:, [2, 1]].flatten(1, 2))

        local = torch.device("cpu")
        npu = SimpleNamespace(
            current_stream=lambda: SimpleNamespace(synchronize=lambda: None), current_device=lambda: 0
        )
        self.create = Mock()
        self.comm = SimpleNamespace(available=True, disabled=False, device=local, close=Mock())
        fakes = {
            "vllm.distributed.utils": SimpleNamespace(StatelessProcessGroup=SimpleNamespace(create=self.create)),
            "vllm_ascend.distributed.device_communicators.pyhccl": SimpleNamespace(
                PyHcclCommunicator=lambda group, device: self.comm
            ),
        }
        for ctx in (
            patch.dict(sys.modules, fakes),
            patch.object(torch, "npu", npu, create=True),
            patch.object(torch, "device", return_value=local),
        ):
            ctx.start()
            self.addCleanup(ctx.stop)

    def _broadcast(self, route, expected, responses, calls):
        def broadcast(tensor, src, stream):
            i = len(calls)
            self.assertEqual(route.members[src], route.order[expected[i]])
            if src == self.comm.rank:
                self.assertTrue(self.torch.equal(tensor, responses[i]))
            else:
                tensor.copy_(responses[i])
            calls.append(src)

        return broadcast

    def test_every_participant_sees_owner_first_and_final_helper_last(self):
        torch = self.torch
        for width in (2, 4, 8):
            route = engine("groups").FixedGroups(list(range(8)), {16: width}, block=2).route(7, 16)
            expected = [0, 0, *range(1, width), 0, *range(width), *range(width), width - 1]
            responses = self.prefixes + [torch.tensor([r]) for r in range(1, width)]
            responses.append(torch.arange(16))
            responses.extend(
                torch.full(self.cfg.shape(16 // width), r + 1, dtype=torch.bfloat16) for r in range(width * 2)
            )
            responses.append(torch.ones((1, 4), dtype=torch.bfloat16))
            hashes = set()
            for rank, device in enumerate(route.order):
                self.comm.rank = route.members.index(device)
                self.comm.world_size = width
                self.comm.close.reset_mock()
                calls = []

                self.comm.broadcast = self._broadcast(route, expected, responses, calls)
                with group_link(route, device, 29587, self.cfg) as wire:
                    self.create.assert_called_with(host="127.0.0.1", port=29587, rank=self.comm.rank, world_size=width)
                    if rank == 0:
                        hashes.add(wire.warm_owner(self.layers, self.pages))
                    else:
                        prefixes, digest = wire.warm_helper()
                        hashes.add(digest)
                        for i, prefix in enumerate(self.prefixes):
                            self.assertTrue(torch.equal(prefixes[i], prefix))
                    for i in range(len(calls), len(expected)):
                        root = expected[i]
                        payload = responses[i] if rank == root else None
                        self.assertTrue(torch.equal(wire.hot(root, responses[i].shape, payload), responses[i]))
                    wire.finish()
                    self.assertEqual(wire.hot.calls, 2 * width + 2)
                self.comm.close.assert_called_once_with()
            self.assertEqual(len(hashes), 1)

    def test_truncated_trial_always_closes_group(self):
        route = engine("groups").FixedGroups([2, 3], {16: 2}, block=2).route(3, 16)
        self.comm.rank, self.comm.world_size = 1, 2
        self.comm.broadcast = lambda tensor, src, stream: tensor.fill_(1) if src == 0 else None
        with (
            self.assertRaisesRegex(RuntimeError, "Incomplete G5 append"),
            group_link(route, 3, 29587, self.cfg) as wire,
        ):
            with self.assertRaisesRegex(RuntimeError, "Incomplete G5 prefix"):
                wire.hot(0, (16,))
            wire.warm_owner(self.layers, self.pages)
        self.comm.close.assert_called_once_with()
