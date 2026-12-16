# SPDX-License-Identifier: Apache-2.0
"""CPU guards for the single warmup row and actual mixed append layout."""

from __future__ import annotations

import unittest
from copy import deepcopy
from types import SimpleNamespace as NS

import torch
from g1_split import Layout
from g2_bootstrap import engine

LAYOUT = engine("layout")
CFG = Layout(prefix=8, half=4, block=2, layers=2, kv_heads=1, dim=4, hidden=8)


class MixedLayoutFixture(unittest.TestCase):
    def setUp(self):
        self.layers = [
            NS(layer_name=name, kv_cache=torch.zeros((2, 12, 2, 1, 4), dtype=torch.bfloat16)) for name in ("one", "two")
        ]
        # A shared immutable first page, two independent decodes, and nonconsecutive append blocks.
        self.md = NS(
            causal=True,
            num_actual_tokens=10,
            actual_seq_lengths_q=[1, 2, 10],
            seq_lens_list=[5, 4, 16],
            block_tables=torch.tensor(
                [
                    [1, 2, 3, 0, 0, 0, 0, 0, 0],
                    [1, 4, 0, 0, 0, 0, 0, 0, 0],
                    [1, 5, 6, 7, 8, 9, 11, 10, 0],
                ],
                dtype=torch.int32,
            ),
            slot_mapping=torch.tensor([6, 9, 16, 17, 18, 19, 22, 23, 20, 21], dtype=torch.int32),
        )
        self.metadata = dict.fromkeys(("one", "two"), self.md)
        self.ids = torch.arange(10, dtype=torch.int32)
        self.positions = torch.tensor([4, 3, *range(8, 16)])

    def mixed(self):
        return LAYOUT.check_mixed(self.metadata, self.layers, self.ids, self.positions, list(range(2, 10)), 2, CFG)


class MixedLayoutTest(MixedLayoutFixture):
    def test_only_active_table_rows_reach_attention(self):
        active = self.md.block_tables
        self.md.block_tables = torch.cat((active, torch.zeros_like(active)))
        batch = self.mixed()
        self.assertTrue(torch.equal(batch.table, active))
        self.assertEqual(batch.pages.tolist(), [1, 5, 6, 7, 8, 9, 11, 10])
        self.md.block_tables = active[:2]
        with self.assertRaisesRegex(RuntimeError, "Invalid block table"):
            self.mixed()

    def test_decodes_and_append_use_logical_order(self):
        result = self.mixed()
        self.assertEqual(result.lengths, [5, 4, 16])
        self.assertIs(result.table, self.md.block_tables)
        self.assertEqual(result.slots.dtype, torch.int32)
        self.assertTrue(torch.equal(result.slots, self.md.slot_mapping))
        self.assertEqual(result.pages.dtype, torch.long)
        self.assertEqual(result.pages.tolist(), [1, 5, 6, 7, 8, 9, 11, 10])
        self.metadata["two"] = deepcopy(self.md)
        self.metadata["two"].block_tables[2, 1] = 2
        with self.assertRaisesRegex(RuntimeError, "layouts differ"):
            self.mixed()

    def test_reject_wrong_queries_tokens_or_slots(self):
        for field, index, bad in (
            (self.ids, 2, 55),
            (self.positions, 0, 7),
            (self.positions, 9, 14),
            (self.md.actual_seq_lengths_q, 0, 8),
            (self.md.seq_lens_list, -1, 15),
            (self.md.slot_mapping, 0, 7),
            (self.md.slot_mapping, 8, 22),
            (self.md.block_tables, (0, 1), 0),
            (self.md.block_tables, (2, 1), 12),
            (self.md.block_tables, (2, 1), 1),
        ):
            with self.subTest(index=index, bad=bad):
                old = int(field[index])
                field[index] = bad
                with self.assertRaises(RuntimeError):
                    self.mixed()
                field[index] = old

    def test_reject_write_to_another_requests_visible_page(self):
        # Still consistent with the request's own slots, but now aliases another request's write.
        for row, col, page in ((2, 1, 3), (0, 1, 8)):
            with self.subTest(row=row, col=col):
                table = self.md.block_tables
                old = int(table[row, col])
                table[row, col] = page
                with self.assertRaisesRegex(RuntimeError, "Shared writable"):
                    self.mixed()
                table[row, col] = old

    def test_prime_requires_last_prefix_slot(self):
        self.md.num_actual_tokens = 1
        self.md.actual_seq_lengths_q = [1]
        self.md.seq_lens_list = [8]
        self.md.block_tables = self.md.block_tables[2:].long()
        self.md.slot_mapping = torch.tensor([15])
        pages = LAYOUT.check_prime(self.metadata, self.layers, CFG)
        self.md.block_tables[0, 1] = 2
        self.assertEqual(pages.tolist(), [1, 5, 6, 7])
        self.md.slot_mapping[0] -= 1
        with self.assertRaisesRegex(RuntimeError, "Slot mapping"):
            LAYOUT.check_prime(self.metadata, self.layers, CFG)
        self.md.slot_mapping[0] += 1
        self.md.seq_lens_list = [7]
        with self.assertRaisesRegex(RuntimeError, "exact final KV length"):
            LAYOUT.check_prime(self.metadata, self.layers, CFG)
