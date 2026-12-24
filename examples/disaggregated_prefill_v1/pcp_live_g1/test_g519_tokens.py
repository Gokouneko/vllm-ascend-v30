# SPDX-License-Identifier: Apache-2.0
"""Exercise private, EOS-aware G5.18 output comparisons using CPU fixtures."""

import json
import unittest
from copy import deepcopy

import g519_tokens
from g2_audit import compare_rows
from test_g59_inputs import _Characters


def _turns(append, reuse="", bg=()):
    def row(text):
        return dict(prompt_ids=[999999], output_ids=list(map(ord, text)))

    return dict(prime=row("ok"), append=row(append), reuse=row(reuse), bg=[row(text) for text in bg])


def _comparison(left, right):
    diff = compare_rows(left, right)
    first = [
        dict(turn=r["turn"], index=r["index"], position=r["position"])
        for r in diff["mismatches"]
        if r["field"] == "output_ids"
    ]
    return dict(
        first_changes=first,
        same_outputs=diff["same_outputs"],
        same_inputs=dict(append=True, reuse=True),
        eligible=dict(append=True, reuse=True),
        background_changes=[
            dict(stream=r["index"], first=r["position"], relation="after") for r in first if r["turn"] == "bg"
        ],
    )


class TestG519Tokens(unittest.TestCase):
    def compare(self, left, right, comparison=None):
        tokenizer = _Characters()
        tokenizer.no_padding()
        tokenizer.no_truncation()
        return g519_tokens.compare(
            left,
            right,
            comparison or _comparison(left, right),
            tokenizer,
            dict(append="123456", reuse="789012"),
        )

    def test_forced_tail_and_unscored_reuse(self):
        left = _turns("123456<|im_end|>ABC", "789012", ["xyz", "abdd"])
        right = _turns("123456<|im_end|>XBY", "789011", ["xyz", "zbdd"])
        right["reuse"]["prompt_ids"].append(1)
        comparison = _comparison(left, right)
        comparison["eligible"]["reuse"] = comparison["same_inputs"]["reuse"] = False
        result = self.compare(left, right, comparison)
        append, reuse, bg = result["changes"]
        self.assertEqual((append["first"], append["different"]), (16, 2))
        self.assertEqual((append["left_eos"], append["right_eos"]), ("after", "after"))
        self.assertTrue(append["visible_equal"] and append["answer_complete"])
        self.assertEqual(append["quality"], "both_correct")
        self.assertEqual((reuse["comparable"], reuse["eligible"], reuse["quality"]), (False, False, "excluded"))
        self.assertEqual(bg, dict(turn="bg", index=1, first=0, different=1, comparable=True, relation="after"))
        for private in ("999999", "123456", "789012", "im_end", "ABC", "output_ids", "sha256"):
            self.assertNotIn(private, json.dumps(result))

    def test_boundaries_and_complete_first_number(self):
        for left, right, eos, complete, quality in (
            ("123456<|endoftext|>", "123456x<|im_end|>!!", ("at", "before"), True, "both_correct"),
            ("123456.", "1234567", ("none", "none"), False, "lost"),
            ("123450", "123456", ("none", "none"), False, "gained"),
            ("1 123456", "2 123456", ("none", "none"), False, "both_wrong"),
        ):
            with self.subTest(left=left, right=right):
                row = self.compare(_turns(left), _turns(right))["changes"][0]
                self.assertFalse(row["visible_equal"])
                self.assertEqual((row["left_eos"], row["right_eos"]), eos)
                self.assertEqual((row["answer_complete"], row["quality"]), (complete, quality))

    def test_no_change_and_stale_summary(self):
        a, b = _turns("ABC", bg=["xyz"]), _turns("ABZ", bg=["xy!"])
        self.assertEqual(self.compare(a, a), dict(changes=[]))
        pair = _comparison(a, b)
        for field in ("first_changes", "background_changes", "same_outputs"):
            stale = deepcopy(pair)
            if field == "same_outputs":
                stale[field] = True
            else:
                stale[field][0]["position" if field == "first_changes" else "first"] += 1
            with self.subTest(field=field), self.assertRaises(ValueError):
                self.compare(a, b, stale)
