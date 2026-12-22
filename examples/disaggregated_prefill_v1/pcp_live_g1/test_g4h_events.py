# SPDX-License-Identifier: Apache-2.0
"""Check the native agreement denominator, first differences and independent controls."""

from __future__ import annotations

import json
import unittest
from copy import deepcopy

from g4h_events import compare
from test_g4g_events import _groups


def _quartets():
    groups = _groups(16)
    for i, group in enumerate(groups):
        group["A"] = deepcopy(group["E"])
        group["A"]["summary"].update(g4f_arm="A", index=len(groups) * 3 + i)
    return groups


class TestG4HEvents(unittest.TestCase):
    def test_native_agreement_is_per_stream_and_position_includes_repeat(self):
        groups = _quartets()
        group = groups[1]
        group["R"]["turns"]["bg"][0]["output_ids"][-1] = 123456
        group["R"]["mixed"][2]["mixed_positions"] = [4]
        for i, first in enumerate((4, 1, 3, 6)):
            group["A"]["turns"]["bg"][i]["output_ids"][first] = 456789
        group["A"]["mixed"][3]["mixed_positions"] = [3]
        result = compare(groups)
        counts = result["native_agree"]["A"]
        self.assertEqual((counts["eligible"], counts["changed"]), (63, 3))
        self.assertEqual(counts["aligned"], dict(eligible=61, before_all=1, at_or_between=0, after_all=0))
        self.assertEqual(counts["shifted"], dict(eligible=2, before_all=0, at_or_between=1, after_all=1))
        self.assertEqual(result["native_agree"]["E"]["changed"], 0)
        self.assertEqual(result["B1_vs_A"]["changed"], 4)
        self.assertEqual(result["B1_vs_R"]["changed"], 1)
        self.assertEqual(counts["same_position_late"], 0)

    def test_late_differences_require_an_independent_native_trajectory(self):
        groups = _quartets()
        for label in ("E", "A"):
            for row in groups[1][label]["turns"]["bg"][:3]:
                row["output_ids"][4] = 123456
        for pair in (0, 2, 3):
            for row in groups[pair]["R"]["turns"]["bg"][:3]:
                row["output_ids"][4] = 123456
        groups[3]["R"]["turns"]["bg"][1]["output_ids"][-1] = 456789
        for group in groups[3::2]:
            for label in ("B1", "R"):
                group[label]["mixed"][2]["mixed_positions"] = [3]
        result = compare(groups)
        for row in result["native_agree"].values():
            self.assertEqual(row["same_position_late"], 3)
            self.assertEqual(row["native_controls"], dict(seen=1, not_seen=1, no_other_native=1))
            self.assertEqual([e["native_control"] for e in row["examples"]], ["seen", "not_seen", "no_other_native"])
        for sensitive in ("private-", "987654", "123456", "456789"):
            self.assertNotIn(sensitive, json.dumps(result))

    def test_reject_dynamic_trial_from_different_group(self):
        groups = _quartets()
        groups[2]["A"]["summary"]["index"] = groups[1]["B1"]["summary"]["index"]
        with self.assertRaises(ValueError):
            compare(groups)
