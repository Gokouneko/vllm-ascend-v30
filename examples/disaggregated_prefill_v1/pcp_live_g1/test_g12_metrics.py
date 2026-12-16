# SPDX-License-Identifier: Apache-2.0
"""CPU coverage of projection layouts, bitwise changes and independent FP64 rows."""

import json
import math
import unittest

import torch
from g1_split import Layout
from g12_metrics import summarize

L = Layout(prefix=8, half=6, block=2, hidden=4)


def outputs(y):
    return {name: y.clone() for name in ("native", "A", "B", "C", "D", "A2")}


class TestProjectionMetrics(unittest.TestCase):
    def setUp(self):
        self.x = torch.ones(12, 4, dtype=torch.bfloat16)
        self.weight = torch.eye(4, dtype=torch.bfloat16)

    def test_fp64_projection_transpose_and_bias(self):
        # Accumulating the first three terms in FP32 would lose the middle 1.
        self.x[0] = torch.tensor([2**25, 1, -(2**25), 2])
        w = torch.tensor([[1, 0, 0, 0], [1, 2, 0, 0], [1, 0, 0, 0], [1, 0, 0, 3]], dtype=torch.bfloat16).T
        bias = torch.tensor([1, 2, 1, -1], dtype=torch.bfloat16)
        y = torch.nn.functional.linear(self.x.double(), w.double(), bias.double()).bfloat16()
        r = summarize(outputs(y), self.x, w, bias, L)
        self.assertEqual(r["status"], "G12_MATCH")
        self.assertEqual([s["abs_position"] for s in r["reference"]], [8, 11, 13, 14, 19])
        self.assertTrue(all(e["max_abs"] == 0 for s in r["reference"] for e in s["errors"].values()))

    def test_same_split_drift_and_offset_sensitive_change(self):
        out = outputs(self.x)
        for name in ("B", "C"):
            out[name][2, 3] = 2
            out[name][4, :2] = torch.tensor([3, 4])
        out["B"][7, 0] = -1
        r = summarize(out, self.x, self.weight, None, L)
        self.assertEqual(r["status"], "G12_DIFF")
        self.assertEqual(r["findings"], {"D": "split_diff_padding_matches", "H": "view_only"})
        d = r["comparisons"]["A_vs_B"]["D"]
        self.assertEqual((d["different_values"], d["different_positions"]), (3, 2))
        self.assertEqual((d["first_at"], d["max_at"], d["max_abs"]), ([10, 3], [12, 1], 3))
        self.assertAlmostEqual(d["relative_l2"], math.sqrt(14 / 24))
        ref = {s["abs_position"]: s["errors"] for s in r["reference"]}
        self.assertEqual(ref[10]["B"]["max_abs"], 1)
        self.assertEqual(ref[12]["C"]["max_abs"], 3)
        self.assertEqual(ref[15]["B"]["relative_l2"], 1)

    def test_signed_zero_is_distinct_from_a_later_numeric_difference(self):
        self.x.zero_()
        out = outputs(self.x)
        out["B"][0, 0] = -0.0
        out["C"][7, 2] = -0.0
        out["C"][8, 1] = 2
        r = summarize(out, self.x, self.weight, None, L)
        self.assertEqual(r["findings"], {"D": "signed_zero_only", "H": "clone_only"})
        d = r["comparisons"]["A_vs_B"]["D"]
        self.assertTrue(d["signed_zero_only"])
        self.assertIsNone(d["first_numeric_at"])
        h = r["comparisons"]["A_vs_C"]["H"]
        self.assertEqual((h["first_at"], h["first_numeric_at"]), ([15, 2], [16, 1]))
        self.assertEqual(h["signed_zero_differences"], 1)
        self.assertFalse(h["signed_zero_only"])
        self.assertIsNone(h["relative_l2"])
        self.assertEqual(r, json.loads(json.dumps(r, allow_nan=False)))

    def test_invalid_base_suppresses_both_halves_and_rejects_bad_inputs(self):
        for name in ("native", "A2"):
            out = outputs(self.x)
            out[name][0, 0] = 2
            r = summarize(out, self.x, self.weight, None, L)
            self.assertEqual((r["status"], set(r["findings"].values())), ("G12_INVALID", {"invalid_baseline"}))
        for override in (
            dict(outputs={"A": self.x}),
            dict(outputs=dict(outputs(self.x), B=self.x[:-1])),
            dict(weight=self.weight.float()),
            dict(x=self.x * math.inf),
            dict(bias=torch.full((4,), math.nan, dtype=torch.bfloat16)),
        ):
            args = dict(outputs=outputs(self.x), x=self.x, weight=self.weight, bias=None, layout=L)
            with self.assertRaises(ValueError):
                summarize(**{**args, **override})
