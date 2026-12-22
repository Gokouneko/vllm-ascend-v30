# SPDX-License-Identifier: Apache-2.0
"""Exercise native, routed and cross-load controls in the read-only G4H review."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import review_g4h


def _group(cell, pair, offset, n):
    return {
        arm: dict(
            trial=offset + i,
            cell=cell,
            pair=pair,
            input=2,
            arm=arm,
            mode="C" if arm == "E" else "B1",
            suffix=2048 if cell == 2 else 4096,
            background=n,
            append=f"private-{cell}",
            prompts=[f"private-{j}" for j in range(n)],
            outputs=[(555555, 999999, 111111, 777777)] * n,
            positions=[2] * n,
            slots=list(range(n)),
            before=[2] * n,
        )
        for i, arm in enumerate(("B1", "R", "A", "E"))
    }


class TestReviewG4H(unittest.TestCase):
    def test_recurrence_needs_identical_prompt_and_complete_output(self):
        observed = _group(2, 14, 168, 8)
        other = _group(1, 10, 120, 16)
        repeat = _group(2, 4, 48, 8)
        candidate = observed["A"]
        candidate["outputs"][7] = (555555, 999999, 111111, 222222)
        candidate["slots"][6:] = [7, 6]
        candidate["positions"][2] = 3
        candidate["outputs"][6] = (555555, 123456, 111111, 777777)
        other["R"]["outputs"][7] = candidate["outputs"][7]
        other["B1"]["outputs"][7] = (555555, 999999, 111111, 333333)
        other["A"]["prompts"][7] = "different"
        other["A"]["outputs"][7] = candidate["outputs"][7]
        repeat["R"]["outputs"][7] = candidate["outputs"][7]
        repeat["R"]["positions"][7] = 3

        result = review_g4h._cases([observed, other, repeat])
        self.assertEqual(len(result), 1)
        event = result[0]
        self.assertEqual((event["mode"], event["arm"], event["trial"]), ("B1", "A", 170))
        self.assertEqual(event["vs_candidate"]["R"]["changed_before_send"], [6])
        self.assertEqual(event["vs_candidate"]["B1"]["shifted_positions"], [2])
        self.assertEqual(event["vs_candidate"]["B1"]["shifted_slots"], [6, 7])
        self.assertFalse(event["vs_candidate"]["B1"]["same_mixed_inputs_and_order"])
        controls = event["streams"][1]["controls"]
        self.assertNotIn("4096x16/A/B1", controls)
        self.assertEqual(controls["4096x16/B1/B1"]["same_site"], [120])
        self.assertFalse(controls["4096x16/B1/B1"]["matches"])
        self.assertEqual(
            controls["4096x16/R/B1"]["matches"],
            [dict(trial=121, same_position=True, same_slot=False, same_append=False)],
        )
        self.assertEqual(controls["2048x8/R/B1"]["trials"], [49])
        self.assertFalse(controls["2048x8/R/B1"]["matches"][0]["same_position"])
        for private in ("private", "999999", "123456", "222222", "333333"):
            self.assertNotIn(private, json.dumps(result))

    def test_missing_evidence_or_disagreeing_summary_does_not_export_cases(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            self.assertEqual(review_g4h.review(folder), dict(status="G4H_FAIL", failed_stage=["config"]))
            (folder / "summary.json").write_text("{}")
            report = dict(status="G4H_REVIEW", cases=["private"])
            with (
                patch("g3_verify.verify", return_value=report),
                patch("g4h_verify.compact", return_value=dict(status="G4H_REVIEW")),
            ):
                self.assertEqual(review_g4h.review(folder), dict(status="G4H_FAIL", failed_stage=["summary"]))
