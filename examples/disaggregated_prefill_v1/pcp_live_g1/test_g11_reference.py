# SPDX-License-Identifier: Apache-2.0
"""Check sampled GQA against full CPU attention on a tiny append."""

import json
import unittest

import torch
from g1_split import Layout
from g11_reference import reference


class TestReference(unittest.TestCase):
    def test_causal_gqa_and_first_differences(self):
        cfg = Layout(prefix=8, half=6, block=2, kv_heads=2, dim=4)
        rng = torch.Generator().manual_seed(19884)
        q = torch.randn((2 * cfg.half, 4, cfg.dim), generator=rng).bfloat16()
        kv = torch.randn(cfg.shape(cfg.end), generator=rng).bfloat16()
        k, v = kv.double().repeat_interleave(2, dim=2).unbind()
        mask = torch.ones(len(q), cfg.end, dtype=torch.bool).tril(diagonal=cfg.prefix)
        expected = torch.nn.functional.scaled_dot_product_attention(
            q.double().transpose(0, 1), k.transpose(0, 1), v.transpose(0, 1), attn_mask=mask, scale=0.375
        ).transpose(0, 1)
        outputs = {name: expected.bfloat16() for name in ("native", "A", "A2", "B", "C1", "C2")}
        outputs["B"][1, 2, 0] += 1
        outputs["B"][2, 2, 0] += 1
        outputs["C2"][cfg.half + 2, 0, 2] += 1
        samples = reference(q, kv, outputs, 0.375, cfg)
        self.assertEqual([s["abs_position"] for s in samples], [8, 9, 11, 13, 14, 16, 19])
        for s in samples:
            row = s["abs_position"] - cfg.prefix
            self.assertEqual(s["visible_tokens"], cfg.prefix + row + 1)
            for name, actual in outputs.items():
                delta = actual[row].double() - expected[row]
                metrics = s["errors"][name]
                self.assertAlmostEqual(metrics["max_abs"], delta.abs().max().item(), places=12)
                self.assertAlmostEqual(metrics["relative_l2"], (delta.norm() / expected[row].norm()).item(), places=12)

    def test_zero_reference_and_nonfinite_sample(self):
        cfg = Layout(prefix=2, half=1, block=1, kv_heads=1, dim=2)
        q = torch.zeros((2, 1, 2), dtype=torch.bfloat16)
        kv = torch.zeros(cfg.shape(cfg.end), dtype=torch.bfloat16)
        outputs = {name: q.clone() for name in ("native", "A", "A2", "B", "C1", "C2")}
        outputs["A2"][0, 0, 0] = 1
        samples = json.loads(json.dumps(reference(q, kv, outputs, 0.5, cfg), allow_nan=False))
        self.assertEqual(len(samples), 2)
        self.assertEqual(samples[0]["errors"]["native"]["relative_l2"], 0.0)
        self.assertIsNone(samples[0]["errors"]["A2"]["relative_l2"])
        outputs["B"][0, 0, 0] = float("nan")
        with self.assertRaisesRegex(ValueError, "Non-finite"):
            reference(q, kv, outputs, 0.5, cfg)
