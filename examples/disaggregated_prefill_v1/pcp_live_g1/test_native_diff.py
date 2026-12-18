# SPDX-License-Identifier: Apache-2.0
"""Numerical and input checks for offline native PCP comparisons."""

import json
import math
import unittest

import numpy as np
from native_diff import logits_diff, measure


class NativeDiffTest(unittest.TestCase):
    def test_bf16_strided_coordinates_and_reference_norm(self):
        ref = np.full((1024, 1024), 0x3F80, np.uint16)[:, ::2]  # 1.0
        actual = ref.copy()
        self.assertIsNone(measure(ref, actual)["first_at"])
        actual[600, 17] = 0x4000  # 2.0
        actual[1000, 7] = 0xBF80  # -1.0
        result = measure(ref, actual)
        self.assertEqual(result["first_at"], [600, 17])
        self.assertEqual((result["different_values"], result["different_numeric"]), (2, 2))
        self.assertEqual(result["max_abs"], 2.0)
        self.assertAlmostEqual(result["relative_l2"], math.sqrt(5 / ref.size))
        self.assertEqual(result, json.loads(json.dumps(result, allow_nan=False)))

    def test_signed_zero_and_zero_norm(self):
        for dtype, negative_zero in ((np.uint16, 0x8000), (np.float32, -0.0)):
            with self.subTest(dtype=dtype):
                ref = np.zeros(2, dtype=dtype)
                actual = np.array([negative_zero, 0], dtype=dtype)
                report = measure(ref, actual)
                self.assertEqual((report["different_values"], report["different_numeric"]), (1, 0))
                self.assertEqual(report["relative_l2"], 0.0)
                actual[1] = 1
                self.assertIsNone(measure(ref, actual)["relative_l2"])

    def test_reject_even_identical_nonfinite_bits(self):
        for bad in (np.array([0xFF80, 0x7FC0], np.uint16), np.array([np.nan, np.inf], np.float32)):
            with self.subTest(dtype=bad.dtype), self.assertRaises(ValueError):
                measure(bad, bad)

    def test_invalid_shapes_and_types(self):
        x = np.ones(2, dtype=np.float32)
        for a, b in ((x, x[:1]), (x, x.astype(np.uint16)), (x[:0], x[:0]), (x[0], x[0]), (x, [1, 1])):
            with self.subTest(a=a, b=b), self.assertRaises(ValueError):
                measure(a, b)
        for bad in (x[:1], x[None], x.astype(np.uint16)):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                logits_diff(bad, bad)

    def test_logits_winner_ties_and_extreme_margin(self):
        ref = np.array([4, 4, 3], np.float32)
        result = logits_diff(ref, np.array([3, 5, 4], np.float32))
        self.assertEqual(result["top1"], [0, 1])
        self.assertFalse(result["top1_match"])
        self.assertEqual(result["margin"], [0.0, 1.0])
        peak = float(np.finfo(np.float32).max)
        x = np.array([peak, -peak], np.float32)
        result = logits_diff(x, x[::-1])
        self.assertEqual(result["margin"], [2 * peak, 2 * peak])
        self.assertEqual(result["relative_l2"], 2.0)


if __name__ == "__main__":
    unittest.main()
