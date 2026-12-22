# SPDX-License-Identifier: Apache-2.0
"""Validate compact G5.3 errors and greedy observations on small BF16 and FP32 captures."""

import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from g53_numeric import compare, logits_pair


class TestG53Numeric(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.store = Path(tmp.name)
        self.zeros = self.save([0, 0])
        self.ones = self.save([0x3F80, 0x3F80])
        self.base = dict(
            suffix=2,
            vocab_size=3,
            k=[self.zeros, self.ones],
            v=[self.ones, self.ones],
            logits=self.save([1, 3, 2], np.float32),
            reuse_first=1,
        )

    def save(self, values, dtype=np.uint16):
        data = np.array(values, dtype=dtype)
        key = hashlib.sha256(data).hexdigest()
        data.tofile(self.store / f"{key}.bin")
        return key

    def diff(self, candidate, reference=None):
        return compare(self.store, reference or self.base, candidate, layers=2, heads=1, dim=1)

    def test_different_peaks_and_winner(self):
        reference = dict(self.base, v=[self.ones, self.save([0x4100, 0x4100])])  # 8, 8
        candidate = dict(
            self.base,
            k=[self.zeros, self.save([0x4000, 0x4000])],  # 2, 2
            v=[self.ones, self.save([0x4100, 0x4120])],  # 8, 10
            logits=self.save([4, 1, 2], np.float32),
            reuse_first=0,
        )
        report = self.diff(candidate, reference)
        self.assertEqual((report["first_kv_layer"], report["changed_kv_tensors"]), (1, 2))
        self.assertEqual((report["changed_k_layers"], report["changed_v_layers"]), (1, 1))
        self.assertEqual((report["kv_values"], report["different_values"], report["different_numeric"]), (8, 3, 3))
        peak, absolute = report["worst_relative_l2"], report["worst_max_abs"]
        self.assertEqual((peak["layer"], peak["field"], peak["relative_l2"]), (1, "k", 1.0))
        self.assertEqual((absolute["layer"], absolute["field"], absolute["max_abs"]), (1, "v", 2.0))
        self.assertEqual(absolute["first_at"], [1, 0, 0])
        logits = report["reuse_logits"]
        self.assertFalse(logits["top1_match"])
        self.assertFalse(logits["output_match"])
        self.assertEqual((logits["margin"], logits["max_abs"]), ([1.0, 2.0], 3.0))
        self.assertNotIn("top1", logits)
        self.assertNotIn("first_at", logits)
        raw = json.dumps(report, allow_nan=False)
        self.assertNotIn(candidate["logits"], raw)
        self.assertNotIn(str(self.store), raw)

    def test_unchanged_kv_and_tied_maxima(self):
        report = self.diff(self.base)
        self.assertIsNone(report["first_kv_layer"])
        self.assertIsNone(report["worst_max_abs"])
        self.assertEqual(report["changed_kv_tensors"], 0)
        tied = self.save([3, 3, 2], np.float32)
        result = logits_pair(self.store, tied, tied, 3, 1, 0)
        self.assertEqual(result["margin"], [0, 0])
        self.assertTrue(result["top1_match"])
        self.assertFalse(result["output_match"])
        for bad in (-1, 3, 2, False):
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, "greedy"):
                logits_pair(self.store, tied, tied, 3, 1, bad)

    def test_signed_zero_and_undefined_relative_error(self):
        candidate = dict(self.base, k=[self.save([0x8000, 0]), self.ones], v=[self.ones, self.zeros])
        report = self.diff(candidate)
        self.assertEqual((report["first_kv_layer"], report["first_numeric_kv_layer"]), (0, 1))
        self.assertEqual((report["different_values"], report["different_numeric"]), (3, 2))
        report = self.diff(self.base, candidate)
        self.assertIsNone(report["worst_relative_l2"]["relative_l2"])
        json.dumps(report, allow_nan=False)

    def test_reject_missing_corrupt_and_invalid_shapes(self):
        for change in (
            dict(suffix=1),
            dict(vocab_size=4),
            dict(k=[self.ones]),
            dict(v=[self.ones, self.save([1])]),
            dict(logits="a" * 64),
            dict(logits="../" + "b" * 61),
        ):
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.diff(dict(self.base, **change))
        (self.store / f"{self.ones}.bin").write_bytes(b"abcd")
        with self.assertRaisesRegex(ValueError, "digest"):
            self.diff(self.base)

    def test_identical_nonfinite_data_rejected(self):
        for change in (dict(k=[self.ones, self.save([0x7F80, 0])]), dict(logits=self.save([0, 1, np.nan], np.float32))):
            bad = dict(self.base, **change)
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, "Non-finite"):
                self.diff(bad, bad)
