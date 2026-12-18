# SPDX-License-Identifier: Apache-2.0
"""Exercise the native prefill observer on CPU with noncontiguous cache pages."""

from __future__ import annotations

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS

import torch
from g1_split import Layout
from native_plan import LENGTHS, STAGES, partition, prompt
from native_worker import Capture, _pages

N = LENGTHS[0]
CFG = Layout(prefix=0, half=N // 2, hidden=2, layers=2, kv_heads=1, dim=1)
PAGES = list(range(2 * (N // CFG.block), 0, -2))
REPLICATED = ("kv_0", "kv_1", "hidden", "logits")


class Projection(torch.nn.Module):
    def forward(self, x):
        return x + 1, None


class QkvProjection(torch.nn.Module):
    def forward(self, x):
        return torch.cat([x + 1, x + 2], dim=1), None


class Model(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.model = NS(layers=[])
        for i in range(CFG.layers):
            cache = torch.zeros(2, max(PAGES) + 1, CFG.block, 1, 1, dtype=torch.bfloat16)
            for page in PAGES:
                cache[:, page] = page + i
            attn = NS(layer_name=str(i), kv_cache=cache)
            modules = NS(attn=attn, qkv_proj=QkvProjection(), o_proj=Projection())
            self.model.layers.append(NS(self_attn=modules, mlp=torch.nn.Identity()))

    def forward(self, input_ids, positions):
        x = torch.stack((input_ids % 31, positions % 31), dim=1).bfloat16()
        for layer in self.model.layers:
            qkv, _ = layer.self_attn.qkv_proj(x)
            x, _ = layer.self_attn.o_proj(qkv[:, : CFG.hidden])
            x = layer.mlp(x)
        return x

    def compute_logits(self, hidden_states):
        return hidden_states.float() * 3


def metadata(pcp):
    table = torch.tensor([PAGES])
    slots = torch.tensor([page * CFG.block + offset for page in PAGES for offset in range(CFG.block)])
    order = [pos for rank in range(pcp) for pos in partition(N, pcp, rank)]
    md = NS(
        block_tables=table if pcp == 1 else None,
        slot_mapping=slots[order],
        uses_pcp_sharded_layout=pcp == 2,
        num_actual_tokens=N // pcp,
        pcp_local_num_input_tokens=N // pcp,
        causal=True,
        attn_state="prefill",
    )
    ctx = NS(global_block_tables=[table], global_slot_mappings=slots[None]) if pcp == 2 else None
    return md, ctx


class TestNativeWorker(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.model = Model()
        self.tokens = torch.tensor(prompt(N))

    def test_unmodified_forward_and_global_cache_order(self):
        full = self.model(self.tokens, torch.arange(N))
        expected_logits = self.model.compute_logits(full[-1:])
        for pcp, rank in ((1, 0), (2, 0), (2, 1)):
            with self.subTest(pcp=pcp, rank=rank):
                folder = self.root / f"{pcp}-{rank}"
                capture = Capture(folder, self.model, pcp, rank, N, CFG)
                md, ctx = metadata(pcp)
                capture.install(lambda md=md, ctx=ctx: (dict.fromkeys(("0", "1"), md), ctx))
                pos = torch.tensor(partition(N, pcp, rank))
                self.assertTrue(torch.equal(self.model(self.tokens[pos], pos), full[pos]))
                # Sampling sees the same restored global last row on both ranks.
                self.assertTrue(torch.equal(self.model.compute_logits(full[-1:]), expected_logits))
                self.assertEqual(capture.finish(), rank)
                record = json.loads((folder / "rank.json").read_text())
                self.assertEqual(record["positions"], pos.tolist())
                self.assertEqual(record["qkv_rows"], [len(pos)] * CFG.layers)
                self.assertEqual(record["pages"], PAGES)
                for stage in STAGES:
                    width = 2 * CFG.hidden if stage == "qkv_output" else CFG.hidden
                    self.assertEqual((folder / f"{stage}.bin").stat().st_size, len(pos) * width * 2)
                for name in REPLICATED:
                    self.assertEqual((folder / f"{name}.bin").exists(), rank == 0)
                if pcp == 1:
                    baseline = record["sha256"]
                    expected = torch.tensor(PAGES, dtype=torch.bfloat16).repeat_interleave(CFG.block).repeat(2)
                    self.assertEqual((folder / "kv_0.bin").read_bytes(), expected.view(torch.int16).numpy().tobytes())
                else:
                    for name in REPLICATED:
                        self.assertEqual(record["sha256"][name], baseline[name])
                self.assertTrue(torch.equal(self.model(self.tokens, torch.arange(N)), full))
                self.assertTrue(torch.equal(self.model.compute_logits(full[-1:]), expected_logits))

    def test_missing_split_and_incomplete_observations(self):
        md, ctx = metadata(2)
        capture = Capture(self.root / "bad", self.model, 2, 1, N, CFG)
        capture.install(lambda: (dict.fromkeys(("0", "1"), md), ctx))
        with self.assertRaisesRegex(ValueError, "head-tail"):
            self.model(self.tokens, torch.arange(N))
        md.uses_pcp_sharded_layout = False
        pos = torch.tensor(partition(N, 2, 1))
        with self.assertRaisesRegex(ValueError, "metadata"):
            self.model(self.tokens[pos], pos)
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            capture.finish()
        self.assertNotIn("forward", vars(self.model))
        self.assertNotIn("compute_logits", vars(self.model))

    def test_bad_slots_and_pages(self):
        for pcp in (1, 2):
            md, ctx = metadata(pcp)
            md.slot_mapping[0] = md.slot_mapping[1]
            with self.assertRaisesRegex(ValueError, "write slots"):
                _pages(md, ctx, N, pcp, CFG, 0, partition(N, pcp, 0))
        md, ctx = metadata(2)
        md.slot_mapping[[-1, -2]] = md.slot_mapping[[-2, -1]]
        with self.assertRaisesRegex(ValueError, "write slots"):
            _pages(md, ctx, N, 2, CFG, 1, partition(N, 2, 1))
        md, ctx = metadata(2)
        ctx.global_slot_mappings = ctx.global_slot_mappings.flip(1)
        with self.assertRaisesRegex(ValueError, "Global cache"):
            _pages(md, ctx, N, 2, CFG, 0, partition(N, 2, 0))
        ctx.global_block_tables[0][0, 0] = PAGES[1]
        with self.assertRaisesRegex(ValueError, "physical pages"):
            _pages(md, ctx, N, 2, CFG, 0, partition(N, 2, 0))
