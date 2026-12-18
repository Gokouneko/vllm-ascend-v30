# SPDX-License-Identifier: Apache-2.0
"""Ensure G4C branches retain timing context and use only eligible same-arm repeats."""

from __future__ import annotations

import json
import unittest

from g4c_events import events
from test_g4c_metrics import _pairs
from test_g4r_positions import _items


class TestG4CEvents(unittest.TestCase):
    def test_all_branches_and_repetition_controls(self):
        pairs = _pairs()
        left, right = pairs[0]
        for i in range(3):
            right["turns"]["bg"][i]["output_ids"][i] = 789000 + i
        right["mixed"][2]["mixed_positions"] = [2]
        # A different input has the same alternate output. It must not count.
        for idx in (1, 2):
            pairs[idx][0]["turns"]["bg"][2]["output_ids"][2] = 789002
        pairs[2][0]["mixed"][2]["mixed_positions"] = [2]
        pairs[4][0]["turns"]["append"]["prompt_sha256"] = "different-append"
        pairs[6][0]["turns"]["bg"][2]["prompt_sha256"] = "different-bg"
        # Matching only the first divergent token is insufficient.
        pairs[2][1]["turns"]["bg"][2]["output_ids"][-1] = 777777
        result = events(pairs)
        self.assertEqual(result["changed"], 5)
        self.assertEqual(result["changed_by_position"], {"same": 3, "different": 2})
        before, at, later = result["details"][:3]
        self.assertEqual(before["received_before_send"], [True, True])
        self.assertEqual(at["vs_mixed"], ["at", "at"])
        self.assertEqual(later["vs_mixed"], ["after", "at"])
        self.assertEqual(later["trials"], [1, 0])
        self.assertEqual(later["slots"], [[2], [3]])
        self.assertEqual(later["g4c_stream"], 1)
        baseline = later["controls"]["B1"]
        self.assertTrue(baseline["other_output_seen"])
        self.assertEqual(
            baseline["observations"], [dict(trial=4, mixed_position=2, vs_own_position="different", output="opposite")]
        )
        candidate = later["controls"]["L"]
        self.assertEqual(candidate["eligible"], 3)
        self.assertEqual([obs["output"] for obs in candidate["observations"]], ["other", "opposite", "opposite"])
        for secret in ("789002", "777777", "900001", "private-prompt", "private-output", "different-bg"):
            self.assertNotIn(secret, json.dumps(result))

    def test_no_peer_or_no_matching_input(self):
        for phase in ("warmup", "trace"):
            left, right = _items(phase)
            for row, arm in ((left, "B1"), (right, "L")):
                row["summary"].update(append_arm=arm, g4c_stream=1)
            right["turns"]["bg"][2]["output_ids"][3] = 55555
            right["mixed"][2]["mixed_positions"] = [2]
            event = events([(left, right)])["details"][0]
            self.assertEqual(event["phase"], phase)
            self.assertIsNone(event["controls"]["B1"]["other_output_seen"])
            self.assertEqual(event["controls"]["L"]["eligible"], 0)
            if phase == "trace":
                self.assertEqual(event["trace_exclusion"], "different_position")
            else:
                self.assertNotIn("trace_exclusion", event)
        pairs = _pairs()
        pairs[0][1]["turns"]["bg"][0]["output_ids"][1] = 88888
        pairs[0][1]["turns"]["append"]["prompt_sha256"] = "other-input"
        event = events(pairs)["details"][0]
        self.assertFalse(event["same_input"])
        self.assertEqual(event["controls"]["B1"]["observations"], [])

    def test_no_duplicate_trial_or_cross_phase_control(self):
        pairs = _pairs()
        with self.assertRaises(ValueError):
            events([pairs[0], pairs[0]])
        pairs[0][0]["summary"]["phase"] = "warmup"
        with self.assertRaises(ValueError):
            events(pairs)
