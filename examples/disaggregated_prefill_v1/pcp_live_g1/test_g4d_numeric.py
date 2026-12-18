# SPDX-License-Identifier: Apache-2.0
"""Check mixed-step tensor alignment, repeat evidence and numerical integrity without an NPU."""

from __future__ import annotations

import copy
import hashlib
import json
import math
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from g4d_numeric import compact, compare


class NumericTest(unittest.TestCase):
    def _save(self, values, dtype=np.uint16):
        data = np.asarray(values, dtype=dtype)
        key = hashlib.sha256(data).hexdigest()
        data.tofile(self.store / f"{key}.bin")
        return key

    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.store = Path(tmp.name)
        ones = self._save([0x3F80, 0x3F80])
        zeros = self._save([0, 0])
        state = dict(d_k=[ones, ones], h_k=[ones, ones], d_v=[zeros, ones], h_v=[zeros, ones], last_hidden=ones)
        self.ref = dict(
            prompt_sha256="a" * 64,
            prefix_sha256="b" * 64,
            suffix=4,
            vocab_size=3,
            g4=dict(append_state=state),
            top1=[0, 1],
            append_logits_sha256=self._save([0, 8, 2], np.float32),
        )
        self.candidate = copy.deepcopy(self.ref)

    def report(self, reference=None):
        return compare(self.store, reference or self.ref, self.candidate, layers=2, heads=1, dim=1, hidden=2)

    def test_identical_evidence_and_tied_max(self):
        self.ref["append_logits_sha256"] = self.candidate["append_logits_sha256"] = self._save([8, 8, 2], np.float32)
        summary = compact(self.report())
        self.assertEqual(summary["logits"]["margin"], [0, 0])
        self.assertEqual((summary["d_kv_changed"], summary["h_kv_changed"], summary["kv_changed"]), (0, 0, 0))

    def test_halves_are_one_logical_tensor(self):
        state = self.candidate["g4"]["append_state"]
        state["h_k"][1] = self._save([0x3F80, 0x4000])
        state["d_v"][1] = state["h_v"][1] = self._save([0x4000, 0x4000])
        state["last_hidden"] = self._save([0, 0x3F80])
        self.candidate.update(top1=[1, 2], append_logits_sha256=self._save([0, 1, 3], np.float32))
        result = self.report()
        self.assertEqual(result["kv"]["layer_1_k"]["first_at"], [3, 0, 0])
        self.assertAlmostEqual(result["kv"]["layer_1_k"]["relative_l2"], 0.5)
        summary = compact(result)
        self.assertEqual(summary["logits"]["top1"], [1, 2])
        self.assertAlmostEqual(summary["hidden"]["relative_l2"], math.sqrt(0.5))
        self.assertEqual([summary[k] for k in ("d_kv_changed", "h_kv_changed", "kv_changed")], [1, 2, 2])
        self.assertEqual(summary["kv_peak_relative_l2_tensor"], "layer_1_v")
        self.assertEqual(summary["kv_peak"]["relative_l2"], 1.0)
        self.assertEqual(json.loads(json.dumps(summary, allow_nan=False)), summary)
        state["h_v"][0] = state["h_v"][1]
        self.assertIsNone(compact(self.report())["kv_peak"]["relative_l2"])

    def test_identity_and_shape(self):
        for field, bad in (
            ("prompt_sha256", "c" * 64),
            ("prefix_sha256", "c" * 64),
            ("suffix", 3),
            ("vocab_size", 4),
            ("top1", [1, 0]),
            ("top1", [-1]),
            ("append_logits_sha256", "../" + "a" * 61),
        ):
            with self.subTest(field=field), self.assertRaises(ValueError):
                self.candidate = dict(self.ref, **{field: bad})
                self.report()

    def test_corrupt_store_and_incomplete_layers(self):
        state = self.candidate["g4"]["append_state"]
        state["h_v"].pop()
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            self.report()
        self.candidate = copy.deepcopy(self.ref)
        path = self.store / (state["d_k"][0] + ".bin")
        for data, error in ((b"x", "size"), (b"xxxx", "digest")):
            path.write_bytes(data)
            with self.subTest(error=error), self.assertRaisesRegex(ValueError, error):
                self.report()

    def test_nonfinite_even_when_hashes_match(self):
        for field in ("last_hidden", "kv", "logits"):
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, "Non-finite"):
                self.candidate = copy.deepcopy(self.ref)
                if field == "logits":
                    self.candidate["append_logits_sha256"] = self._save([0, 1, np.inf], np.float32)
                elif field == "last_hidden":
                    self.candidate["g4"]["append_state"][field] = self._save([0x7F80, 0])
                else:
                    self.candidate["g4"]["append_state"]["h_k"][0] = self._save([0, 0x7FC0])
                self.report(reference=self.candidate)
