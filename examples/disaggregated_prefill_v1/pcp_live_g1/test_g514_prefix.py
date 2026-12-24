# SPDX-License-Identifier: Apache-2.0
"""CPU checks for the packed G5.14 warm prefix against the original page gather."""

import unittest
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch

import torch
from g1_split import Layout, gather
from g2_bootstrap import engine

PREFIX = engine("prefix")
CFG = Layout(prefix=12, block=2, layers=4, kv_heads=2, dim=4)


class TestPackedPrefix(unittest.TestCase):
    def setUp(self):
        rng = torch.Generator().manual_seed(19886)
        # The physical cache has extra space between pages.
        self.layers = [
            SimpleNamespace(kv_cache=torch.randn(2, 12, 3, 2, 4, generator=rng).bfloat16()[:, :, :2])
            for _ in range(CFG.layers)
        ]

    def test_runs_and_single_copy_preserve_layer_kv_page_order(self):
        for ids, expected in (
            ([6, 7, 8, 9, 10, 11], ((6, 6),)),
            ([9, 10, 3, 4, 5, 2], ((9, 2), (3, 3), (2, 1))),
            ([7, 6, 2, 1, 11, 8], ((7, 1), (6, 1), (2, 1), (1, 1), (11, 1), (8, 1))),
        ):
            for n, dtype in ((1, torch.int32), (4, torch.int64)):
                with self.subTest(ids=ids, n=n):
                    layers = self.layers[:n]
                    pages = torch.tensor(ids, dtype=dtype)
                    runs = PREFIX.page_runs(pages, CFG)
                    self.assertEqual(runs, expected)
                    original = [layer.kv_cache.clone() for layer in layers]
                    reference = torch.stack([gather(cache, pages) for cache in original])
                    with patch.object(torch, "cat", wraps=torch.cat) as cat:
                        packed = PREFIX.pack_prefix(layers, runs, CFG)
                        cat.assert_called_once()
                    self.assertEqual(packed.shape, (n, *CFG.shape(CFG.prefix)))
                    self.assertEqual(packed.dtype, torch.bfloat16)
                    self.assertTrue(packed.is_contiguous())
                    self.assertTrue(torch.equal(packed, reference))
                    packed.zero_()
                    self.assertTrue(all(torch.equal(cache, layer.kv_cache) for layer, cache in zip(layers, original)))
                    self.assertEqual(pages.tolist(), ids)

    def test_invalid_tables(self):
        pages = torch.arange(1, 7)
        for bad in (
            pages.float(),
            pages.bool(),
            pages.view(2, 3),
            pages[:-1],
            pages - 1,
            -pages,
            torch.tensor([1, 2, 3, 1, 5, 6]),
        ):
            with self.subTest(pages=bad), self.assertRaises(ValueError):
                PREFIX.page_runs(bad, CFG)
        for cfg in (replace(CFG, prefix=0), replace(CFG, prefix=13), replace(CFG, block=0)):
            with self.subTest(cfg=cfg), self.assertRaises(ValueError):
                PREFIX.page_runs(pages, cfg)

    def test_audit_rejects_wrong_logical_order_even_if_all_helpers_agree(self):
        from g514_link import _check_sources

        pages = torch.tensor([9, 10, 3, 4, 5, 2])
        runs = PREFIX.page_runs(pages, CFG)
        packet = PREFIX.pack_prefix(self.layers, runs, CFG)
        _check_sources(self.layers, runs, pages, packet, CFG)
        with self.assertRaisesRegex(RuntimeError, "prefix bytes"):
            _check_sources(self.layers, runs, pages, packet.flip(0), CFG)

    def test_bounds_and_malformed_runs(self):
        for runs in ((), ((0, 6),), ((7, 6),), ((1, 5),), ((1, 3), (3, 3)), ((1, 6), (8, 0)), ((True, 6),)):
            with self.subTest(runs=runs), self.assertRaises(ValueError):
                PREFIX.pack_prefix(self.layers, runs, CFG)
        for n in (0, 2, 3):
            with self.subTest(n=n), self.assertRaises(ValueError):
                PREFIX.pack_prefix(self.layers[:n], ((6, 6),), CFG)
        k, v = self.layers[-1].kv_cache
        for pair in ((k,), (k, v[:-1]), (k, v.float()), (k, v[:, :, :, :2])):
            self.layers[-1].kv_cache = pair
            with self.assertRaises(ValueError):
                PREFIX.pack_prefix(self.layers, ((6, 6),), CFG)
