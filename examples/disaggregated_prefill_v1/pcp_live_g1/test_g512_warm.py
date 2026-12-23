# SPDX-License-Identifier: Apache-2.0
"""G5.12 owner prefix timing on CPU with a deterministic clock and a synchronous fake wire."""

import hashlib
import itertools
import unittest
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import torch
from g1_split import Layout
from g2_transport import warm_owner
from g5_link import _GroupWire


class TestPrefixTiming(unittest.TestCase):
    def setUp(self):
        self.cfg = Layout(prefix=4, half=8, block=2, layers=2, kv_heads=1, dim=2, hidden=4)
        self.pages = torch.tensor([2, 1])
        self.layers, self.prefixes = [], []
        digest = hashlib.sha256()
        for i in range(self.cfg.layers):
            kv = torch.arange(24, dtype=torch.bfloat16).view(2, 3, 2, 1, 2) + i
            self.layers.append(NS(kv_cache=kv.unbind()))
            prefix = kv[:, [2, 1]].flatten(1, 2)
            self.prefixes.append(prefix)
            digest.update(prefix.view(torch.int16).numpy())
        self.expected = digest.hexdigest()
        self.clock = Mock(side_effect=itertools.count(step=1_000_000))
        self.stream = NS(synchronize=Mock())
        for context in (
            patch("g2_transport.time", NS(monotonic_ns=self.clock)),
            patch.object(torch, "npu", NS(current_stream=lambda: self.stream), create=True),
        ):
            context.start()
            self.addCleanup(context.stop)

    def test_local_prefix_and_optional_timing(self):
        self.assertEqual(warm_owner(None, self.layers, self.pages, self.cfg), self.expected)
        self.clock.assert_not_called()
        timing = {}
        self.assertEqual(warm_owner(None, self.layers, self.pages, self.cfg, timing=timing), self.expected)
        self.assertEqual(
            timing, dict(prefix_gather_ms=2.0, prefix_broadcast_ms=0.0, prefix_hash_ms=2.0, prefix_ack_ms=0.0)
        )
        self.stream.synchronize.assert_not_called()

    def test_group_clock_covers_only_owner_and_preserves_wire(self):
        for width in (2, 4):
            for rank in range(width):
                calls = []

                def broadcast(tensor, src, stream, *, rank=rank, calls=calls):
                    if src:
                        tensor.fill_(src)
                    elif rank:
                        tensor.copy_(self.prefixes[len(calls)])
                    else:
                        self.assertTrue(torch.equal(tensor, self.prefixes[len(calls)]))
                    calls.append(src)

                self.stream.synchronize.reset_mock()
                self.clock.reset_mock()
                comm = NS(rank=rank, device=torch.device("cpu"), broadcast=broadcast)
                group = _GroupWire(comm, self.cfg, width)
                if rank == 0:
                    timing = {}
                    digest = group.warm_owner(self.layers, self.pages, timing=timing)
                    self.assertEqual(
                        timing,
                        dict(prefix_gather_ms=2.0, prefix_broadcast_ms=2.0, prefix_hash_ms=2.0, prefix_ack_ms=1.0),
                    )
                    self.assertTrue(all(type(x) is float for x in timing.values()))
                else:
                    prefixes, digest = group.warm_helper()
                    self.clock.assert_not_called()
                    self.assertTrue(all(torch.equal(a, b) for a, b in zip(prefixes, self.prefixes)))
                self.assertEqual(digest, self.expected)
                self.assertEqual(calls, [0, 0, *range(1, width)])
                self.assertEqual(self.stream.synchronize.call_count, 2 * len(calls))
