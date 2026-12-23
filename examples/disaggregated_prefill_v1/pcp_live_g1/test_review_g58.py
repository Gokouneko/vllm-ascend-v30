# SPDX-License-Identifier: Apache-2.0
"""Prove only invariants shared by every feasible G5.8 decode assignment."""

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
import g58_verify
import review_g58
from g1_verify import digest
from g5_plan import save
from test_g5_verify import _load, _write_rows
from test_g58_verify import _archive, _scores


def _build(root):
    folders = _archive(root)
    for (source, arm), folder in folders.items():
        if source != 7:
            continue
        # Give logical streams 0 and 1 identical token pairs at the mixed step. Each has two possible slots.
        rows = [json.loads(line) for line in (folder / "requests.jsonl").read_text().splitlines()]
        second = next(r for r in rows if r["turn"] == "bg" and r["index"] == 1)
        second["output_ids"][32] = 24000
        second["output_sha256"] = digest(second["output_ids"])
        _write_rows(folder, rows)
        worker = _load(folder / "worker.json")
        for i in (0, 1):
            slot = worker["top1"].index(24000 + i)
            worker["top1"][slot] = 24000
            maximum = 1.0
            if arm in ("n6144", "native_n6144") or (arm.endswith("_repeat") and i):
                maximum = 2.0
            worker["g53_mixed_logits"][slot] = _scores(root, 24000, maximum)
        save(folder / "worker.json", worker)
    return folders


class TestReviewG58(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        stack = ExitStack()
        cls.addClassCleanup(stack.close)
        cls.root = Path(stack.enter_context(tempfile.TemporaryDirectory()))
        cls.folders = _build(cls.root)
        stack.enter_context(patch.object(g53_numeric, "compare", partial(g53_numeric.compare, heads=1, dim=1)))
        cls.summary = g58_verify.verify(cls.root)
        save(cls.root / "summary.json", cls.summary)

    def test_review_resolves_only_unconditional_matches_and_differences(self):
        output = self.root / "review.json"
        with patch.object(sys, "argv", ["review_g58.py", str(self.root), "--out", str(output)]):
            review_g58.main()
            data = output.read_text()
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                review_g58.main()
            self.assertEqual(data, output.read_text())
        self.assertNotRegex(data, r"[0-9a-f]{64}|token_id|24000|request")
        report = json.loads(data)
        self.assertTrue(report["summary_verified"])
        self.assertEqual(report["status"], self.summary["status"])
        totals = report["totals"]
        self.assertEqual((totals["pairs"], totals["observations"], totals["previously_incomparable"]), (28, 224, 14))
        self.assertEqual((totals["equal"], totals["different"], totals["unresolved"]), (214, 4, 6))
        self.assertEqual((totals["recovered_equal"], totals["recovered_different"]), (4, 4))
        d7 = report["cases"][0]["comparisons"]
        self.assertEqual(d7["native_triton_vs_triton"]["recovered_equal"], [0, 1])
        self.assertEqual(d7["triton_vs_n6144"]["recovered_different"], [0, 1])
        self.assertFalse(d7["triton_vs_n6144"]["decode_rows_equal_unordered"])
        repeat = d7["triton_repeat_vs_n6144_repeat"]
        self.assertTrue(repeat["decode_rows_equal_unordered"])
        self.assertEqual(repeat["ambiguous_logits"], [0, 1])

    def test_history_position_and_row_multiplicity(self):
        def row(*positions):
            options = [dict(slot=i, position=p) for i, p in enumerate(positions)]
            return dict(steps=[options], prompts=["prompt"], outputs=[[1, 2, 3]], mixed=["x"] * len(options))

        left = row(1, 1)
        self.assertEqual(review_g58._outcome(left, row(2), 0), "position_changed")
        self.assertEqual(review_g58._outcome(left, row(1, 2), 0), "ambiguous_position")
        self.assertEqual(review_g58._outcome(left, dict(row(1), outputs=[[4, 2, 3]]), 0), "history_changed")
        self.assertEqual(review_g58._outcome(left, dict(row(1), outputs=[[1, 3, 3]]), 0), "equal")
        inputs = dict(decode_inputs=([5] * 3, [6] * 3), decode_top1=[7] * 3)
        a = review_g58._rows(dict(inputs, mixed=["a", "a", "b", "append"]))
        b = review_g58._rows(dict(inputs, mixed=["b", "a", "b", "append"]))
        self.assertNotEqual(a, b)

    def test_reject_stale_summary(self):
        path = self.root / "summary.json"
        self.addCleanup(path.write_bytes, path.read_bytes())
        save(path, dict(self.summary, trials=35))
        with self.assertRaisesRegex(ValueError, "summary"):
            review_g58.review(self.root)

    def test_reject_missing_ambiguous_scores_without_emitting_paths(self):
        path = self.folders[7, "triton"] / "worker.json"
        self.addCleanup(path.write_bytes, path.read_bytes())
        worker = _load(path)
        worker["g53_mixed_logits"][6] = "f" * 64
        save(path, worker)
        with (
            patch.object(sys, "argv", ["review_g58.py", str(self.root)]),
            redirect_stderr(io.StringIO()) as err,
            self.assertRaises(SystemExit),
        ):
            review_g58.main()
        self.assertNotIn(str(self.root), err.getvalue())
        self.assertNotIn("f" * 64, err.getvalue())
