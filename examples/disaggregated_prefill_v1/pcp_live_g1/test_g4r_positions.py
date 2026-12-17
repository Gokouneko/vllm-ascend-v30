# SPDX-License-Identifier: Apache-2.0
"""Check the timing-independent reconstruction of background token differences."""

from __future__ import annotations

import json
import unittest

from g4r_diagnosis import diagnose
from g4r_positions import position_review
from g32_plan import FOCUS
from test_g4r_diagnosis import _pair


def _items(phase, *, number=0):
    pair = _pair(number, 16)
    for side, record in enumerate(pair):
        record["summary"].update(
            g4_label="B1" if not side or phase == "validation" else "S",
            mode="B1" if not side else "AUTO" if phase == "validation" else "C",
            pair=number + 1,
            index=number * 2 + side,
            cell=0,
            phase=phase,
        )
        turns = record["turns"]
        for turn in ("prime", "reuse", "append"):
            turns[turn] = dict(prompt_ids=[811111], output_ids=[555555], prompt_sha256="private-prompt")
        for row, mixed in zip(turns["bg"], record["mixed"]):
            row.update(prompt_sha256="private-prompt", output_sha256="private-output")
            mixed.update(before_send=1, ambiguous=False)
        if phase != "trace":
            record["trace"] = {}
    return pair


class TestPositions(unittest.TestCase):
    def test_trace_reports_position_drift_even_when_outputs_differ(self):
        left, right = _items("trace")
        right["mixed"][FOCUS]["mixed_positions"] = [2]
        right["turns"]["bg"][FOCUS]["output_ids"][3] = 998844
        right["turns"]["bg"][FOCUS]["output_sha256"] = "another"
        right["trace"]["tail"] = dict(widths=[16, 16], rows=[16, 16], slots=[0, 0], hidden=["changed", "ok"])
        result = position_review([(left, right)])
        self.assertEqual(result["positions"], {"same": 15, "different": 1})
        self.assertEqual(result["changed_by_position"], {"different": 1})
        row = result["details"][0]
        self.assertEqual(row["route"], "B1-S")
        self.assertEqual(row["focus"]["trajectories"], [0, 1])
        self.assertEqual(row["focus"]["common_tail"]["first_hidden"], 3)
        event = row["background"][0]
        self.assertEqual(event["vs_mixed"], ["after", "after"])
        self.assertEqual(event["slots"], [[FOCUS], [FOCUS + 1]])
        self.assertEqual(event["trace_exclusion"], "different_position")
        self.assertEqual(event["first_output"], 3)
        for secret in ("998844", "900001", "811111", "private-prompt", "private-output", "another"):
            self.assertNotIn(secret, json.dumps(result))

    def test_native_auto_does_not_inherit_the_candidate_label_or_trace(self):
        left, right = _items("validation")
        right["turns"]["bg"][2]["output_ids"][0] = 998844
        right["turns"]["bg"][4]["output_ids"][1] = 998844
        right["mixed"][4]["mixed_positions"] = [2]
        right["turns"]["bg"][5]["output_ids"][2] = 998844
        right["mixed"][5].update(mixed_positions=[1, 2], ambiguous=True)
        right["turns"]["reuse"]["output_ids"] = [999]
        result = position_review([(left, right)])
        self.assertEqual(result["routes"], {"B1-B1": 1})
        self.assertEqual(result["changed_by_position"], {"same": 1, "different": 1, "ambiguous": 1})
        row = result["details"][0]
        self.assertTrue(row["target_changed"])
        self.assertNotIn("common_tail", row["focus"])
        a, b, c = row["background"]
        self.assertEqual(a["received_before_send"], [True, True])
        self.assertNotIn("trace_exclusion", b)
        self.assertEqual(b["received_before_send"], [False, False])
        self.assertEqual(b["vs_mixed"], ["at", "before"])
        self.assertEqual(c["vs_mixed"], ["after", "ambiguous"])

    def test_other_pairs_do_not_repair_original_pairs(self):
        pairs = [_pair(0, 2), _pair(1, 2)]
        pairs[0][1]["mixed"][0]["mixed_positions"] = [2]
        pairs[1][0]["mixed"][0]["mixed_positions"] = [2]
        # One alternative has the right position but a different KV history.
        side = pairs[0][1]
        slot = side["mixed"][0]["slots"][0]
        side["trace"]["layers"][1]["history"][slot] = "different"
        result = diagnose(pairs, 2)
        self.assertEqual(result["paired"]["aligned"], 2)
        self.assertEqual(result["missing_streams"], [0])
        self.assertEqual(result["other_pair_controls"]["aligned"], 3)
        self.assertEqual(result["other_pair_controls"]["excluded"], {"different_kv": 1})
        self.assertEqual(result["other_pair_controls"]["changed"], 0)
