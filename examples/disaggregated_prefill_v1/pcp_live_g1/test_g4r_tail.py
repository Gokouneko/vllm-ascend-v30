# SPDX-License-Identifier: Apache-2.0
"""Check G4R follow-up comparisons across asynchronous append injections."""

from __future__ import annotations

import json
import unittest

from g4r_tail import compare_tail
from g32_plan import FOCUS


def _item(mixed):
    positions = range(mixed + 1, 51)
    tail = dict(
        widths=[16 for _ in positions],
        slots=[5 for _ in positions],
        rows=[16 for _ in positions],
        hidden=[f"{p:064x}" for p in positions],
        request="private-request",
    )
    return dict(mixed=[{}] * FOCUS + [dict(mixed_positions=[mixed])], trace=dict(tail=tail))


class TestG4RTail(unittest.TestCase):
    def test_different_mixed_steps_join_at_absolute_output(self):
        a, b = _item(32), _item(34)
        tail = b["trace"]["tail"]
        tail["widths"][0] = 15
        tail["slots"][1] = 3
        tail["rows"][2] = 32
        tail["hidden"][1] = "b" * 64
        result = compare_tail(a, b, 44)
        self.assertEqual(result["status"], "compared")
        self.assertEqual(result["mixed_positions"], [32, 34])
        self.assertFalse(result["same_mixed_position"])
        self.assertEqual((result["start"], result["end"], result["compared"]), (35, 44, 10))
        self.assertEqual(result["first_hidden"], 36)
        self.assertEqual(result["at_36"], [[16, 5, 16], [16, 3, 16]])
        self.assertEqual(result["at_44"], [[16, 5, 16], [16, 5, 16]])
        self.assertEqual([result[f"first_{k}"] for k in ("widths", "slots", "rows")], [35, 36, 37])
        self.assertNotIn("private-request", json.dumps(result))
        self.assertNotIn("b" * 64, json.dumps(result))

    def test_first_output_is_inclusive_and_no_later_feedback_is_compared(self):
        a, b = _item(34), _item(32)
        a["trace"]["tail"]["hidden"][9] = "d" * 64
        for first, end, hidden in ((43, 43, None), (44, 44, 44), (None, 50, 44)):
            with self.subTest(first=first):
                result = compare_tail(a, b, first)
                self.assertEqual((result["end"], result["first_hidden"]), (end, hidden))
                self.assertEqual("at_44" in result, hidden is not None)

    def test_missing_evidence_and_empty_overlap_are_distinct(self):
        a, b = _item(34), _item(34)
        empty = compare_tail(a, b, 34)
        self.assertTrue(empty["same_mixed_position"])
        self.assertEqual(empty["status"], "no_overlap")
        self.assertEqual(empty["compared"], 0)
        self.assertNotIn("first_hidden", empty)
        del b["trace"]["tail"]["hidden"]
        self.assertEqual(compare_tail(a, b, None)["status"], "unavailable")
        del b["trace"]["tail"]
        self.assertEqual(compare_tail(a, b, None)["status"], "unavailable")
