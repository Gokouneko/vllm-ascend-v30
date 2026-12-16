# SPDX-License-Identifier: Apache-2.0
"""CPU tests for the G1.1 attention comparisons and their interpretation."""

import json
import math
import unittest

import torch
from g1_split import Layout
from g11_metrics import summarize

L = Layout(prefix=8, half=6, block=2, kv_heads=1, dim=2)


def outputs(value=1):
    return {k: torch.full((12, 2, 2), value, dtype=torch.bfloat16) for k in ("native", "A", "A2", "B", "C1", "C2")}


class TestReplayMetrics(unittest.TestCase):
    def test_independent_halves_absolute_coordinates_and_energy(self):
        runs = outputs()
        self.assertEqual(summarize(runs, L)["status"], "G11_MATCH")
        for name in ("B", "C2"):
            runs[name][5, 0, 1] = -1
        for name in ("C1", "C2"):
            runs[name][6, 1] = torch.tensor([2, 3])
            runs[name][10, 0, 1] = 4
        result = summarize(runs, L)
        self.assertEqual(result["status"], "G11_DIFF")
        self.assertEqual(result["findings"], {"D": "split_only", "H": "layout_only"})
        both = result["comparisons"]["A_vs_C2"]
        self.assertEqual(both["D"]["first_abs_position"], 13)
        h = both["H"]
        self.assertEqual((h["different_positions"], h["different_values"], h["values"]), (2, 3, 24))
        self.assertEqual(h["first_at"], [14, 1, 0])
        self.assertEqual(h["max_at"], [18, 0, 1])
        self.assertEqual(h["max_abs"], 3)
        self.assertAlmostEqual(h["relative_l2"], math.sqrt(14 / 24))
        self.assertAlmostEqual(h["first_block_l2"], math.sqrt(5 / 8))
        self.assertEqual(h["interior_l2"], 0)
        self.assertAlmostEqual(h["last_block_l2"], math.sqrt(9 / 8))
        self.assertEqual(result, json.loads(json.dumps(result, allow_nan=False)))

    def test_no_attribution_if_native_or_repeat_disagrees(self):
        for name in ("native", "A2"):
            with self.subTest(name=name):
                runs = outputs()
                runs[name][0, 1, 0] = 2
                runs["C2"][-1, 0, 1] = 3
                result = summarize(runs, L)
                self.assertEqual(result["status"], "G11_INVALID")
                self.assertEqual(result["findings"], {"D": "invalid_baseline", "H": "invalid_baseline"})
                self.assertEqual(result["comparisons"]["A_vs_C2"]["H"]["max_abs"], 2)

    def test_combined_or_cancelling_effects(self):
        runs = outputs()
        runs["C2"][0, 1, 1] = 2
        # The final arm agrees with A on H even though both intermediate arms differ.
        runs["B"][-1, 0, 0] = 2
        runs["C1"][-1, 0, 0] = 3
        result = summarize(runs, L)
        self.assertEqual(result["findings"], {"D": "packed_split_only", "H": "mixed"})
        self.assertEqual(result["comparisons"]["A_vs_C2"]["H"]["different_values"], 0)

    def test_zero_norm_signed_zero_and_extreme_values(self):
        runs = outputs(0)
        runs["C2"][1, 1, 1] = -0.0
        result = summarize(runs, L)
        self.assertEqual(result["status"], "G11_DIFF")
        d = result["comparisons"]["A_vs_C2"]["D"]
        self.assertEqual((d["first_at"], d["max_at"], d["relative_l2"]), ([9, 1, 1], None, 0))
        runs["C2"][2, 0, 1] = torch.finfo(torch.bfloat16).max
        d = summarize(runs, L)["comparisons"]["A_vs_C2"]["D"]
        self.assertIsNone(d["relative_l2"])
        self.assertEqual(d["max_abs"], torch.finfo(torch.bfloat16).max)

    def test_missing_or_invalid_output(self):
        runs = outputs()
        with self.assertRaises(ValueError):
            summarize({k: v for k, v in runs.items() if k != "A2"}, L)
        x = runs["C2"]
        for bad in (x.float(), x[:-1], x[:, :1], x.flatten(1), x * math.inf, x * math.nan):
            with self.subTest(shape=bad.shape, dtype=bad.dtype), self.assertRaises(ValueError):
                summarize(dict(runs, C2=bad), L)


if __name__ == "__main__":
    unittest.main()
