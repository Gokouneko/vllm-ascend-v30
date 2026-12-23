# SPDX-License-Identifier: Apache-2.0
"""Exercise the G5.10 two- and four-rank communicator lifetimes on CPU."""

import unittest
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import torch
from g1_split import Layout
from g2_bootstrap import engine
from g510_link import ResidentGroups


class TestG510Link(unittest.TestCase):
    def setUp(self):
        self.groups = engine("groups").FixedGroups((4, 5, 6, 7), {8: 2, 16: 4}, block=2)
        self.pool = ResidentGroups(5)
        self.addCleanup(self.pool.close)
        self.opened = {}
        op = patch("g510_link.open_comm", side_effect=self._open)
        op.start()
        self.addCleanup(op.stop)
        npu = patch.object(torch, "npu", NS(current_stream=lambda: NS(synchronize=lambda: None)), create=True)
        npu.start()
        self.addCleanup(npu.stop)

    def _open(self, route, device, port):
        self.assertNotIn(port, self.opened)
        comm = NS(
            device=torch.device("cpu"),
            available=True,
            disabled=False,
            rank=route.members.index(device),
            world_size=route.width,
            broadcast=Mock(),
            close=Mock(),
        )
        self.opened[port] = comm
        return comm

    def link(self, index, variant="resident", owner=5, tokens=8, warm=False):
        route = self.groups.route(owner, tokens)
        cfg = Layout(prefix=4, half=tokens // 2, block=2, layers=2, kv_heads=1, dim=2, hidden=4)
        trial = dict(variant=variant, index=index, port=29000 + index, warmup=warm)
        return self.pool.link(route, trial, cfg)

    def complete(self, index, variant="resident", owner=5, tokens=8, warm=False):
        route = self.groups.route(owner, tokens)
        with self.link(index, variant, owner, tokens, warm) as wire:
            self.assertEqual(wire.rank, route.rank(5))
            comm = wire.warm.comm.comm
            comm.broadcast.reset_mock()
            roots = []
            for stage in ("warm", "hot"):
                channel = getattr(wire, stage)
                self.assertEqual((channel.calls, channel.tx_bytes, channel.rx_bytes), (0, 0, 0))
                for src, shape, dtype in channel.wire:
                    roots.append(route.members.index(route.order[src]))
                    payload = torch.zeros(shape, dtype=getattr(torch, dtype)) if src == wire.rank else None
                    channel(src, shape, payload)
            self.assertEqual([c.kwargs["src"] for c in comm.broadcast.call_args_list], roots)
        receipt = wire.lifecycle
        self.assertIs(comm, self.opened[29000 + receipt["created_trial"]])
        self.assertEqual(receipt["variant"], variant)
        self.assertIs(receipt["reused"], index != receipt["created_trial"])
        self.assertIs(receipt["closed"], variant in ("inline", "drain"))
        self.assertEqual(comm.close.call_count, int(receipt["closed"]))
        for key in ("setup_ms", "release_ms"):
            self.assertIsInstance(receipt[key], float)
            self.assertGreaterEqual(receipt[key], 0)
        return receipt["created_trial"]

    def test_groups_keep_physical_ranks_but_each_owner_gets_fresh_transfers(self):
        self.assertEqual(self.complete(0, owner=7, tokens=16, warm=True), 0)
        self.assertEqual(self.complete(1, warm=True), 1)
        self.assertEqual(self.complete(2, owner=4, tokens=16, warm=True), 0)
        self.assertEqual(self.complete(3, "inline"), 3)
        self.assertEqual(self.complete(4, owner=4), 1)
        self.assertEqual(self.complete(5, "inline", owner=7, tokens=16), 5)
        self.assertEqual(self.complete(6, "drain", owner=7, tokens=16), 0)
        self.assertEqual(self.complete(7, "drain"), 1)
        self.pool.close()
        self.assertEqual(len(self.opened), 4)
        for comm in self.opened.values():
            comm.close.assert_called_once_with()

    def test_require_warmup_and_abort_poisoned_group(self):
        for variant in ("resident", "drain"):
            with self.assertRaisesRegex(ValueError, "warm-up"), self.link(1, variant):
                self.fail("Missing link accepted")
        self.complete(2, warm=True)
        with self.assertRaisesRegex(RuntimeError, "failed"), self.link(3):
            raise RuntimeError("failed")
        self.opened[29002].close.assert_called_once_with()
        with self.assertRaisesRegex(ValueError, "warm-up"), self.link(4, warm=True):
            self.fail("An aborted group was recreated")

    def test_truncated_wire_and_nested_borrow(self):
        with (
            self.assertRaisesRegex(RuntimeError, "Incomplete G5 prefix"),
            self.link(0, warm=True),
            self.assertRaisesRegex(ValueError, "overlapping"),
            self.link(1, "inline"),
        ):
            self.fail("Overlapping transfer")
        self.opened[29000].close.assert_called_once_with()
        with self.assertRaisesRegex(RuntimeError, "Incomplete G5 append"), self.link(2, "inline") as wire:
            wire.warm.calls = len(wire.warm.wire)
        self.opened[29002].close.assert_called_once_with()

    def test_shutdown_and_failed_validation(self):
        self.complete(0, warm=True)
        self.complete(1, owner=7, tokens=16, warm=True)
        self.opened[29000].disabled = True
        with self.assertRaisesRegex(RuntimeError, "active HCCL"), self.link(2):
            self.fail("Invalid communicator")
        self.pool.close()
        self.pool.close()
        for comm in self.opened.values():
            comm.close.assert_called_once_with()
        with self.assertRaisesRegex(ValueError, "Closed"), self.link(3, "inline"):
            self.fail("Worker already closed")

    def test_shutdown_in_flight_never_restores_the_borrowed_handle(self):
        with self.assertRaisesRegex(ValueError, "shut down"), self.link(0, warm=True):
            self.pool.close()
        self.opened[29000].close.assert_called_once_with()
