# SPDX-License-Identifier: Apache-2.0
"""Check both ranks' same-input BF16 screening without vLLM or a device."""

from __future__ import annotations

import unittest
from unittest.mock import patch

import torch
from g4b_search import Search


def _search(side, layers=3):
    # Two background rows, four real append rows on each side, ten rows in F.
    choices = [(6, 0), (7, 0), (8, 0), (10, 0)] if side == "D" else [(4, 0), (7, 3), (8, 0), (10, 6)]
    with patch("g4b_search.candidates", return_value=choices):
        return Search(side, 2, 8, layers)


class TestSearch(unittest.TestCase):
    def test_first_bad_layer_is_per_operator_and_full_control_always_runs(self):
        search = _search("H")
        x = torch.arange(1, 17).reshape(4, 4).bfloat16().T
        calls = {"qkv": [], "o": [], "mlp": []}

        def native(name, z):
            return torch.cat((z, torch.zeros_like(z)), dim=1) if name == "qkv" else z + 1

        for layer in range(3):
            for name in calls:

                def forward(z, name=name, layer=layer):
                    calls[name].append((layer, len(z)))
                    start = {4: 0, 7: 3, 8: 0, 10: 6}[len(z)]
                    self.assertTrue(torch.equal(z[start : start + 4], x))
                    y = native(name, z)
                    if name == "qkv":
                        if len(z) == 4 and layer == 1:
                            y[-1, -1] = -0.0  # Numerically equal, different BF16 bits.
                        return y, None
                    if name == "mlp" and len(z) == 7:
                        y[-1, -1] += 1
                    if name == "o" and len(z) == 10 and layer > 0:
                        y[-1, -1] += 1
                    return y

                result = native(name, x)
                search.observe(name, layer, forward, x, (result, None) if name == "qkv" else result)
        self.assertEqual(
            search.finish(),
            dict(qkv=[1, None, None, None], o=[None, None, None, 1], mlp=[None, 0, None, None]),
        )
        self.assertNotIn((2, 4), calls["qkv"])
        self.assertNotIn((1, 7), calls["mlp"])
        self.assertIn((2, 10), calls["o"])
        self.assertEqual([len(v) for v in calls.values()], [11, 12, 10])

    def test_first_decode_row_and_last_append_row_are_both_checked(self):
        search = _search("D", layers=1)
        x = torch.ones((6, 4), dtype=torch.bfloat16)

        def forward(z):
            y = z.clone()
            if len(z) == 6:
                y[0, 0] += 1
            if len(z) == 7:
                y[5, 0] += 1
            return y

        for name in ("qkv", "o", "mlp"):
            search.observe(name, 0, forward, x, x.clone())
        self.assertEqual(search.finish(), dict.fromkeys(("qkv", "o", "mlp"), [0, 0, None, None]))

    def test_reject_pollution_of_live_input_or_output(self):
        for field in ("input", "output"):
            search = _search("D")
            x = torch.zeros((6, 4), dtype=torch.bfloat16)
            y = x.clone()
            victim = x if field == "input" else y

            def corrupt(z, victim=victim):
                victim[0, 0] = -0.0
                return z.clone()

            with self.subTest(field=field), self.assertRaisesRegex(ValueError, f"modified the live {field}"):
                search.observe("o", 0, corrupt, x, y)

    def test_reject_wrong_order_bias_width_and_missing_layers(self):
        search = _search("D")
        x = torch.ones((6, 4), dtype=torch.bfloat16)
        with self.assertRaisesRegex(ValueError, "search layer"):
            search.observe("qkv", 1, lambda z: z, x, x)
        with self.assertRaisesRegex(ValueError, "deferred bias"):
            search.observe("qkv", 0, lambda z: (z, x), x, x)
        with self.assertRaisesRegex(ValueError, "width changed"):
            search.observe("qkv", 0, lambda z: z[:, :2], x, x)
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            search.finish()
