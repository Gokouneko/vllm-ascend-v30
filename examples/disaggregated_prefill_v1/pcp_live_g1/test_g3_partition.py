# SPDX-License-Identifier: Apache-2.0
"""CPU reference for pairing the first and last append quarters on the decode owner."""

from __future__ import annotations

import torch
from test_g1_split import SCALE
from test_g2_execution import MixedModelFixture, cpu_mixed
from test_g2_layout import CFG


def _quarters(length):
    # Offsets exclude the cached prefix and any unrelated decode rows.
    width = length // 4
    return [range(i * width, (i + 1) * width) for i in range(4)]


class TestPairedQuarters(MixedModelFixture):
    def _attention(self, q, pool, segments, owner):
        peers = len(self.layout.lengths) - 1 if owner else 0
        table = self.layout.table[list(range(peers)) + [-1] * len(segments)]
        lengths = self.layout.lengths[:peers] + [CFG.prefix + s.stop for s in segments]
        ends = list(range(1, peers + 1))
        for segment in segments:
            peers += len(segment)
            ends.append(peers)
        return cpu_mixed(q.reshape(len(q), 2, 4), pool, table, lengths, ends, SCALE, CFG)

    def test_paged_kv_and_local_sampling(self):
        pools = [layer.kv_cache.clone() for layer in self.layers]
        expected = self.oracle(pools)
        first, second, third, last = _quarters(CFG.end - CFG.prefix)
        # Physical order is D's two decodes, first and last quarters, then H's middle quarters.
        local = [0, 1] + [2 + i for i in (*first, *last)]
        order = torch.tensor(local + [2 + i for i in (*second, *third)])
        self.assertEqual(local[-1], len(self.ids) - 1)
        x = torch.sin(self.ids[order, None].float() + torch.arange(CFG.hidden)).bfloat16()
        for layer, pool in zip(self.layers, pools):
            q = (x.float() + self.positions[order, None] / 32).bfloat16()
            # Scatter both ranks' contributions through the original nonconsecutive physical slots.
            layer.impl.do_kv_cache_update(
                layer, q[:, None, :4], x[:, None, 4:], layer.kv_cache, self.layout.slots[order].long()
            )
            self.assertTrue(torch.equal(layer.kv_cache, pool))
            d, h = q[: len(local)], q[len(local) :]
            owner = self._attention(d, layer.kv_cache, [first, last], True)
            helper = self._attention(h, layer.kv_cache, [second, third], False)
            # A single right-aligned span ending at the last token leaks future keys into the first quarter.
            merged = self._attention(d, layer.kv_cache, [range(second.stop, last.stop)], True)
            self.assertFalse(torch.equal(merged[2 : 2 + len(first)], owner[2 : 2 + len(first)]))
            x = x + torch.cat((owner, helper))
        actual = torch.nn.functional.normalize(x.float(), dim=-1).bfloat16()
        self.assertTrue(torch.equal(actual[order.argsort()], expected))
        self.assertTrue(torch.equal(actual[: len(local)][[0, 1, -1]], expected[[0, 1, -1]]))

    def test_visible_append_pairs_excluding_background(self):
        # Count valid (query, key) pairs per head per layer, without constructing the full mask.
        prefix = 8192
        parts = _quarters(4096)
        self.assertEqual([prefix + s.stop for s in parts], [9216, 10240, 11264, 12288])
        a, b, c, d = [sum(prefix + i + 1 for i in s) for s in parts]
        self.assertEqual((a + b, c + d), (18_875_392, 23_069_696))
        self.assertEqual((a + d, b + c), (20_972_544, 20_972_544))
