# SPDX-License-Identifier: Apache-2.0
"""Replay small G5.5 archives with tied winners, shifted decode rows and distinct direct comparisons."""

import hashlib
import io
import json
import sys
import tempfile
import unittest
from contextlib import ExitStack, redirect_stderr
from functools import partial
from pathlib import Path
from unittest.mock import patch

import g53_numeric
import g55_verify
import numpy as np
import review_g55
from g1_verify import LAYERS, digest
from g5_plan import save
from test_g5_verify import _load, _write_rows
from test_g55_verify import _archive


def _build(root):
    store = root / "g53-values"
    store.mkdir()

    def persist(array):
        key = hashlib.sha256(array).hexdigest()
        array.tofile(store / f"{key}.bin")
        return key

    def scores(token, other=None, gap=0.0):
        vector = np.zeros(32000, dtype=np.float32)
        vector[token] = 1.0
        if other is not None:
            vector[other] = 1.0 - gap
        return persist(vector)

    folders = _archive(root)
    for (source, arm), folder in folders.items():
        rows = [json.loads(line) for line in (folder / "requests.jsonl").read_text().splitlines()]
        worker = _load(folder / "worker.json")
        reuse = _load(folder / "g53-reuse.json")
        kv = np.zeros((4096 if source == 7 else 2048, 1, 1), dtype=np.uint16)
        reuse["k"] = [persist(kv)] * LAYERS
        reuse["v"] = reuse["k"].copy()
        if arm in ("qkv", "split"):
            # Equal difference counts vs native need not mean these two tensors agree.
            kv[1 if arm == "split" else 2] = 0x3F80
            reuse["k"][5] = persist(kv)
        control = arm in ("native", "native_repeat", "padded")
        worker["g53_mixed_logits"] = [scores(token) for token in worker["top1"]]
        target = next(r for r in rows if r["turn"] == "reuse")
        if source == 7:
            target["output_ids"][0] = 0 if control else 29911
            target["output_sha256"] = digest(target["output_ids"])
            reuse["logits"] = scores(0, 29911) if control else scores(29911, 0, 0.125)
        else:
            reuse["logits"] = scores(target["output_ids"][0])
            slot = worker["top1"].index(24789)
            stream = next(r for r in rows if r["turn"] == "bg" and r["index"] == 0)
            stream["output_ids"][32] = worker["top1"][slot] = 24789 if control else 29872
            stream["output_sha256"] = digest(stream["output_ids"])
            worker["g53_mixed_logits"][slot] = scores(24789, 29872, 0.125) if control else scores(29872, 24789)
        _write_rows(folder, rows)
        save(folder / "worker.json", worker)
        save(folder / "g53-reuse.json", reuse)
    return folders


class TestReviewG55(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        stack = ExitStack()
        cls.addClassCleanup(stack.close)
        cls.root = Path(stack.enter_context(tempfile.TemporaryDirectory()))
        cls.folders = _build(cls.root)
        # Preserve real BF16 digest and element checks while keeping this CPU fixture small.
        reduced = partial(g53_numeric.compare, heads=1, dim=1)
        stack.enter_context(patch.object(g53_numeric, "compare", reduced))
        cls.summary = g55_verify.verify(cls.root)
        save(cls.root / "summary.json", cls.summary)

    def change(self, path, record):
        self.addCleanup(path.write_bytes, path.read_bytes())
        save(path, record)

    def test_tied_winners_direct_comparisons_and_private_cli(self):
        output = self.root / "audit.json"
        with patch.object(sys, "argv", ["review_g55.py", str(self.root), "--out", str(output)]):
            review_g55.main()
            first = output.read_text()
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                review_g55.main()
            self.assertEqual(first, output.read_text())
        report = json.loads(first)
        self.assertTrue(report["summary_verified"])
        self.assertEqual((report["status"], report["linear_backend"]), ("G55_CANDIDATE", "triton"))
        d7, d5 = (c["comparisons"] for c in report["cases"])
        self.assertIsNone(d7["native_vs_candidate"]["focus"])
        reuse = d7["native_vs_candidate"]["reuse"]
        self.assertEqual((reuse["left"]["top_count"], reuse["right"]["other_winner_gap"]), (2, 0.125))
        self.assertTrue(reuse["left"]["other_winner_is_max"])
        self.assertEqual(d7["native_vs_candidate"]["targets"]["reuse"]["changed"], 1)
        self.assertEqual(d7["split_vs_candidate"]["changed_k_layers"], [5])
        self.assertTrue(d7["split_vs_candidate"]["same_outputs"])
        self.assertFalse(d7["split_vs_candidate"]["exact"])
        self.assertEqual(d5["qkv_vs_candidate"]["changed_kv_tensors"], 1)
        focus = d5["native_vs_candidate"]["focus"]
        self.assertEqual((focus["slots"], focus["position"], focus["shared_maxima"]), ([0, 7], 32, 1))
        self.assertTrue(focus["right"]["other_winner_is_max"])
        self.assertFalse(focus["output_match"])
        self.assertEqual(d5["native_vs_candidate"]["changed_comparable_decode_logits"], [0])
        self.assertTrue(d5["split_vs_candidate"]["focus"]["logits_equal"])
        self.assertTrue(d5["split_vs_candidate"]["focus"]["output_match"])
        for pair in (d7, d5):
            self.assertTrue(pair["qkv_out_gate_vs_candidate"]["exact"])
            self.assertTrue(pair["qkv_out_gate_vs_candidate"]["incomparable_decode_streams"])
        self.assertNotRegex(first, r"[0-9a-f]{64}|token_id|24789|29872|29911")
        self.assertNotIn(str(self.root), first)

    def test_reject_inconsistent_summary(self):
        self.change(self.root / "summary.json", dict(self.summary, status="G55_PASS"))
        with self.assertRaisesRegex(ValueError, "summary"):
            review_g55.review(self.root)

    def test_reject_missing_nonfocus_logits_without_disclosing_digest(self):
        path = self.folders[7, "out_mlp"] / "worker.json"
        worker = _load(path)
        worker["g53_mixed_logits"][4] = "a" * 64
        self.change(path, worker)
        with (
            patch.object(sys, "argv", ["review_g55.py", str(self.root)]),
            redirect_stderr(io.StringIO()) as err,
            self.assertRaises(SystemExit),
        ):
            review_g55.main()
        self.assertNotIn("a" * 64, err.getvalue())
        self.assertNotIn(str(self.root), err.getvalue())

    def test_reject_broken_kv(self):
        receipt = _load(self.folders[7, "qkv_out_gate"] / "g53-reuse.json")
        path = self.root / "g53-values" / (receipt["k"][0] + ".bin")
        self.addCleanup(path.write_bytes, path.read_bytes())
        path.write_bytes(b"bad")
        with self.assertRaises(ValueError):
            review_g55.review(self.root)
