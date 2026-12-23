# SPDX-License-Identifier: Apache-2.0
"""Exercise BF16 rounding and sparse projection reference accounting on CPU."""

import json
import unittest
from unittest.mock import patch

import g57_reference as ref
import numpy as np


def _words(values):
    return (np.asarray(values, dtype=np.float32).view(np.uint32) >> 16).astype(np.uint16)


class TestG57Reference(unittest.TestCase):
    def test_direct_rounding_preserves_tiny_residuals_and_ties(self):
        x = _words([[1, 1, 1]])
        weight = _words([[1, 2**-8, 2**-26], [1, 2**-8, 0], [1, 3 * 2**-8, 0], [-1, -(2**-8), -(2**-26)]])
        native = _words([[1, 1, 1 + 2**-7, -1]])
        triton = _words([[1 + 2**-7, 1 + 2**-7, 1 + 2**-6, -1 - 2**-7]])
        result = ref.compare_reference(x, weight, native, triton)
        self.assertEqual(result, dict(different=4, checked=4, native_only=1, triton_only=3, both=0, neither=0))

    def test_mag_boundaries_and_subnormal_spacing(self):
        tiny = 2.0**-133
        values = np.array([tiny / 2, tiny * 1.5, tiny * 127.5, -tiny * 2.5, 2 - 2**-8, 255 * 2.0**120])
        expected = np.array([0, tiny * 2, tiny * 128, -tiny * 2, 2, 255 * 2.0**120])
        np.testing.assert_array_equal(ref._round_bf16(values), expected)
        for value in (np.inf, np.nan, 255.5 * 2.0**120, -(2.0**128)):
            with self.assertRaises(ValueError):
                ref._round_bf16(np.array([value]))

    def test_strided_inputs_signed_zero_and_neither(self):
        x = _words([[1, 0], [0, 1]]).T
        weight = _words([[1, 2, 3], [0, 4, 5]]).T
        native = _words([[1, 0], [2, 3], [7, 5]]).T
        triton = _words([[2, -0.0], [2, 4], [8, 5]]).T
        result = ref.compare_reference(x, weight, native, triton)
        self.assertEqual(result, dict(different=4, checked=4, native_only=1, triton_only=1, both=1, neither=1))
        self.assertEqual(json.loads(json.dumps(result)), result)
        self.assertFalse(any(ref.compare_reference(x, weight, native, native).values()))

    def test_bounded_sample_uses_disagreement_ranks_across_blocks(self):
        native = _words([[1, 1], [0, 1], [1, 1], [0, 1], [1, 1]])
        triton = _words([[1, 0], [1, 1], [1, 1], [1, 1], [0, 1]])
        with patch.object(ref, "_BLOCK_WORDS", 2), patch.object(ref, "MAX_CHECKED", 2):
            result = ref.compare_reference(_words([[1]] * 5), _words([[1], [1]]), native, triton)
        self.assertEqual(result, dict(different=4, checked=2, native_only=1, triton_only=1, both=0, neither=0))

    def test_reject_invalid_inputs_even_if_no_disagreements(self):
        valid = _words([[1]])
        for invalid in (valid.astype(np.int16), valid[0], valid[:0], [[1]], _words([[np.inf]]), _words([[np.nan]])):
            for i in range(4):
                args = [valid] * 4
                args[i] = invalid
                with self.assertRaises(ValueError):
                    ref.compare_reference(*args)
        for i in range(4):
            args = [valid] * 4
            args[i] = _words([[1, 2]])
            with self.assertRaises(ValueError):
                ref.compare_reference(*args)
