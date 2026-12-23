# SPDX-License-Identifier: Apache-2.0
"""Exercise tied maxima, repeat comparisons and private G5.3 reporting with CPU tensors."""

import hashlib
import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

import numpy as np
import review_g53
from g5_plan import WAKE_MATCH, save
from g53_plan import RULES


class TestReviewG53(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.store = self.root / "g53-values"
        self.store.mkdir()
        self.native = self.tensor([-99, 5, 5, 3])
        self.split = self.tensor([-99, 4.875, 5, 4])
        self.alternate = self.tensor([-99, 4.875, 5, 3])

    def tensor(self, values):
        data = np.array(values, dtype=np.float32)
        key = hashlib.sha256(data).hexdigest()
        data.tofile(self.store / f"{key}.bin")
        return key

    def test_tie_membership_and_rank(self):
        report = review_g53._winners(self.store, 4, self.native, self.split, 1, 2)
        self.assertFalse(report["output_match"])
        self.assertEqual(report["shared_maxima"], 1)
        left, right = report["left"], report["right"]
        self.assertEqual((left["top_count"], left["margin"], left["other_winner_rank"]), (2, 0, 1))
        self.assertTrue(left["other_winner_is_max"])
        self.assertEqual((right["top_count"], right["margin"], right["other_winner_gap"]), (1, 0.125, 0.125))
        self.assertEqual(right["other_winner_rank"], 2)
        self.assertFalse(right["other_winner_is_max"])
        # A tie on one side does not imply that the other side's winner was part of that tie.
        other = self.tensor([-99, 2, 4, 5])
        exclusive = review_g53._winners(self.store, 4, self.native, other, 2, 3)
        self.assertEqual(exclusive["shared_maxima"], 0)
        self.assertEqual(exclusive["left"]["other_winner_rank"], 3)
        self.assertEqual(exclusive["left"]["other_winner_gap"], 2)
        tied = review_g53._winners(self.store, 4, self.native, self.native, 2, 1)
        self.assertTrue(tied["logits_equal"])
        self.assertFalse(tied["output_match"])
        self.assertEqual(tied["shared_maxima"], 2)

    def test_reject_corruption_and_non_greedy_tokens(self):
        for digest, token in (
            (self.native, 3),
            (self.native, -1),
            (self.tensor([1, 2, np.nan, 3]), 3),
            (self.tensor([1, 2, 3]), 2),
            ("a" * 64, 1),
        ):
            with self.subTest(token=token), self.assertRaises(ValueError):
                review_g53._winners(self.store, 4, self.native, digest, 1, token)

    def arm(self, trial):
        arm = trial["arm"]
        split = arm in ("split", "split_repeat")
        repeat = arm == "split_repeat"
        slot = int(repeat)
        mixed = [self.native] * 9
        mixed[slot] = self.split if split else self.native
        return dict(
            prefix="private",
            mixed=mixed,
            targets=dict(append=("input", [1]), reuse=("input", [2 if split else 1])),
            steps=[[dict(slot=slot, position=1)] for _ in range(8)],
            prompts=["prompt"] * 8,
            outputs=[[0, 2 if split else 1]] * 8,
            capture=dict(
                vocab_size=4,
                suffix=trial["suffix"],
                k=[self.native] * 2,
                v=[self.native, self.split if repeat else self.native],
                logits=self.alternate if repeat else self.split if split else self.native,
                reuse_first=2 if split else 1,
            ),
        )

    def test_focus_cannot_assume_matching_rows(self):
        left, right = (self.arm(dict(arm=a, suffix=2048)) for a in ("split", "split_repeat"))
        self.assertTrue(review_g53._focus(self.store, 4, left, right, 0)["logits_equal"])
        right["steps"][0].append(dict(slot=0, position=1))
        self.assertIsNone(review_g53._focus(self.store, 4, left, right, 0))
        right["steps"][0] = [dict(slot=1, position=0)]
        self.assertIsNone(review_g53._focus(self.store, 4, left, right, 0))
        right["steps"][0] = [dict(slot=1, position=1)]
        right["outputs"][0] = [3, 2]
        self.assertIsNone(review_g53._focus(self.store, 4, left, right, 0))

    def test_cli_checks_summary_repeat_digests_and_exclusive_output(self):
        spec = dict(
            experiment="G5",
            g53=True,
            wake_match=WAKE_MATCH,
            seed=19886,
            background=8,
            bg_output=128,
            model="/private/model",
            p_device=8,
            devices=[4, 5, 6, 7],
            owners=[4, 5, 6, 7],
            lengths=[2048, 4096],
            rules=RULES,
            link_port=29587,
            pad_projections=False,
        )
        save(self.root / "plan.json", spec)
        saved = self.root / "summary.json"
        save(saved, dict(status="G53_PASS"))
        output = self.root / "review.json"
        argv = ["review_g53.py", str(self.root), "--out", str(output)]
        summary = dict(status="G53_REVIEW")
        with (
            patch.object(review_g53.g53_verify, "verify", return_value=summary),
            patch.object(review_g53.g53_verify, "_capture", side_effect=lambda _, s, t, r: self.arm(t)) as capture,
            patch.object(sys, "argv", argv),
        ):
            with self.assertRaisesRegex(ValueError, "summary"):
                review_g53.review(self.root)
            capture.assert_not_called()
            save(saved, summary)
            review_g53.main()
            self.assertEqual(capture.call_count, 20)
            first = output.read_text()
            with self.assertRaises(SystemExit), redirect_stderr(io.StringIO()):
                review_g53.main()
            self.assertEqual(first, output.read_text())
            with patch.object(sys, "argv", argv[:2]), redirect_stdout(io.StringIO()) as stdout:
                review_g53.main()
            self.assertEqual(first, stdout.getvalue())
        data = json.loads(first)
        self.assertTrue(data["summary_verified"])
        self.assertEqual((data["status"], len(data["cases"])), ("G53_REVIEW", 4))
        self.assertIsNone(data["cases"][0]["split_vs_repeat"]["focus"])
        case = data["cases"][1]
        self.assertEqual(case["comparisons"]["split"]["reuse"]["left"]["top_count"], 2)
        repeat = case["split_vs_repeat"]
        self.assertTrue(repeat["k_equal"] and repeat["append"]["logits_equal"])
        self.assertFalse(repeat["v_equal"] or repeat["reuse"]["logits_equal"])
        self.assertEqual(repeat["changed_v_layers"], [1])
        self.assertEqual(repeat["focus"]["slots"], [0, 1])
        self.assertTrue(repeat["focus"]["logits_equal"])
        for private in (self.native, self.split, self.alternate, "private", str(self.root), "-99", "token_id"):
            self.assertNotIn(private, first)
