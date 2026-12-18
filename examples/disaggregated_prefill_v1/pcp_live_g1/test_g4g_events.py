# SPDX-License-Identifier: Apache-2.0
"""Check trajectory controls, including early differences and excluded position shifts."""

from __future__ import annotations

import json
import unittest

from g4g_events import compare


def _groups(count):
    groups = []
    for pair in range(count + 1):
        group = {}
        for offset, label in enumerate(("B1", "R", "E")):
            summary = dict(
                index=3 * pair + offset,
                pair=pair,
                cell=1,
                background=4,
                suffix=4096,
                phase="timing" if pair else "warmup",
                g4c_stream=1 if pair % 2 else 2,
                g4f_arm=label,
            )
            bg = [
                dict(
                    first_ns=100 + i * 500_000,
                    prompt_sha256="private-bg",
                    request_id="private-request",
                    output_ids=[987654] * 7,
                )
                for i in range(4)
            ]
            group[label] = dict(
                summary=summary,
                turns=dict(bg=bg, append=dict(prompt_sha256="private-append")),
                mixed=[dict(ambiguous=False, mixed_positions=[2]) for _ in bg],
            )
        groups.append(group)
    return groups


class TestTrajectoryEvents(unittest.TestCase):
    def test_count_position_shifts_even_if_outputs_differ(self):
        groups = _groups(8)
        groups[0]["B1"]["turns"]["bg"][0]["output_ids"][0] = 111111
        for group in groups:
            group["U"] = None
        e = groups[1]["E"]
        for i, position in enumerate((0, 3, 6)):
            e["turns"]["bg"][i]["output_ids"][position] = 888888
        for i in (0, 1, 3):
            e["mixed"][i]["mixed_positions"] = [4]
        e["turns"]["bg"][0]["first_ns"] += 5_000_000
        result = compare(groups)
        row = result["B1_vs_E"]
        self.assertEqual((row["pairs"], row["streams"]), (8, 32))
        self.assertEqual((row["pairs_changed"], row["changed"]), (1, 3))
        self.assertEqual((row["pairs_different_position"], row["different_position"]), (1, 3))
        self.assertEqual((row["before_both"], row["at_or_between"], row["after_both"]), (1, 1, 1))
        self.assertEqual(row["same_position_late"], 1)
        self.assertEqual(row["examples"][0]["stream"], 2)
        self.assertEqual(result["R_vs_E"], row)
        self.assertEqual(result["B1_vs_R"]["changed"], 0)
        self.assertEqual(
            result["arrival"]["E"],
            dict(
                first_token_spread_median_ms=1.5,
                first_token_spread_max_ms=4.5,
                mixed_position_range=[2, 4],
                max_position_spread=2,
            ),
        )
        for private in ("private-", "987654", "888888"):
            self.assertNotIn(private, json.dumps(result))

    def test_only_complete_native_trajectories_on_matching_inputs_and_positions(self):
        groups = _groups(24)
        e = groups[1]["E"]
        for row in e["turns"]["bg"]:
            row["output_ids"][4] = 777777
        # Native repeats on the other input and the warmup are ineligible.
        for pair in (0, 2):
            for row in groups[pair]["R"]["turns"]["bg"]:
                row["output_ids"][4] = 777777
        for pair in range(1, len(groups), 2):
            for label in ("B1", "R"):
                if (pair, label) != (1, "B1"):
                    groups[pair][label]["mixed"][2]["mixed_positions"] = [3]
        for row in groups[3]["R"]["turns"]["bg"]:
            row["output_ids"][4] = 777777
        groups[3]["R"]["turns"]["bg"][1]["output_ids"][-1] = 555555
        groups[3]["R"]["turns"]["bg"][3]["prompt_sha256"] = "other-bg"
        groups[5]["R"]["turns"]["append"]["prompt_sha256"] = "other-append"
        groups[5]["R"]["turns"]["bg"][3]["output_ids"][4] = 777777
        result = compare(groups)
        row = result["B1_vs_E"]
        self.assertEqual(row["same_position_late"], 4)
        self.assertEqual(row["e_native_controls"], dict(seen=1, not_seen=2, no_other_native=1))
        self.assertEqual([x["e_native_control"] for x in row["examples"]], ["seen", "not_seen", "no_other_native"])
        self.assertEqual(result["B1_vs_R"]["pairs_changed"], 3)
        self.assertEqual(result["R_vs_E"]["pairs_changed"], 4)

    def test_reject_wrong_pair_and_ambiguous_positions(self):
        for key, value in (("cell", 0), ("index", 3), ("pair", 2), ("g4f_arm", "R"), ("g4c_stream", 2)):
            with self.subTest(key=key), self.assertRaises(ValueError):
                groups = _groups(1)
                groups[1]["E"]["summary"][key] = value
                compare(groups)
        groups = _groups(1)
        groups[1]["R"]["mixed"][0].update(mixed_positions=[2, 3], ambiguous=True)
        with self.assertRaises(ValueError):
            compare(groups)
