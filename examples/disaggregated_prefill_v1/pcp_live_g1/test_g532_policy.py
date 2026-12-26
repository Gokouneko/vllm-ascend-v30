# SPDX-License-Identifier: Apache-2.0
"""Check that G5.32 keeps the original cutoff fixed and counts repeat differences once."""

import unittest
from itertools import product

import g532_verify as confirm
from g5_sweeps import CONFIRM_LENGTHS, CONFIRM_LOADS
from g513_verify import MATCHED
from g531_policy import METRICS


def _cases():
    cases = []
    for seed, length, load in product(range(12), CONFIRM_LENGTHS, CONFIRM_LOADS):
        # Even with PCP faster at every length the preselected plan must keep 2560 local.
        arms = {
            f"{name}{i}": dict(timing=dict.fromkeys(METRICS, latency), correct=dict(append=True, reuse=True))
            for name, latency in (("native", 10), ("pcp", 8))
            for i in (1, 2)
        }
        pairs = {
            f"{a}_vs_{b}": dict(same_inputs=dict(append=True, reuse=True), eligible=dict(append=True, reuse=True))
            for a, b in MATCHED
        }
        cases.append(dict(seed=seed, suffix=length, background=load, arms=arms, comparisons=pairs, output_details={}))
    return cases


class TestConfirmation(unittest.TestCase):
    def test_fixed_rule_counts_disabled_inputs_and_reused_seeds(self):
        report = confirm.evaluate(_cases())
        self.assertTrue(report["offline_only"])
        self.assertEqual(report["fixed_cutoff"], 3072)
        self.assertEqual(report["scored"], 96)
        for name, count in (("off", 0), ("from_2560", 96), ("from_3072", 72), ("from_3584", 48), ("from_4096", 24)):
            result = report["scores"][name]
            self.assertEqual(result["enabled"], count)
            self.assertEqual(result["timing"]["bg_tpot_mean_ms"]["mean_delta"], -2 * count / 96)
            summary = result["per_seed"]["warm_plus_ttft_ms"]
            self.assertEqual(summary["n"], 12)
            self.assertEqual(summary["faster"], 12 if count else 0)
            self.assertEqual(summary["mean_delta"], -2 * count / 96)

    def test_matched_inputs_and_missing_windows_use_common_denominators(self):
        cases = _cases()
        cases[0]["arms"]["pcp1"]["timing"]["full_adjusted_tpot_ms"] = None
        cases[8]["comparisons"]["native1_vs_pcp1"]["same_inputs"]["append"] = False
        cases[8]["comparisons"]["native1_vs_pcp1"]["eligible"]["append"] = False
        result = confirm.evaluate(cases)
        self.assertEqual(result["excluded"], 2)
        for score in result["scores"].values():
            self.assertEqual(score["timing"]["append_ttft_ms"]["n"], 94)
            self.assertEqual(score["per_seed"]["append_ttft_ms"]["n"], 10)
        self.assertEqual(result["paired_quality"]["append"]["different_inputs"], 1)
        self.assertEqual(result["by_length"]["2560"]["full_adjusted_tpot_ms"]["n"], 22)

    def test_quality_separates_answer_loss_visible_suffix_and_different_history(self):
        cases = _cases()
        for i in (1, 2):
            key = f"native{i}_vs_pcp{i}"
            cases[0]["output_details"][key] = dict(
                changes=[
                    dict(turn="append", visible_equal=False, answer_complete=True),
                    dict(turn="bg"),
                ]
            )
            cases[0]["comparisons"][key]["same_inputs"]["reuse"] = False
            cases[0]["comparisons"][key]["eligible"]["reuse"] = False
            cases[1]["comparisons"][key]["eligible"]["reuse"] = False
            cases[2]["arms"][f"pcp{i}"]["correct"]["reuse"] = False
            cases[2]["output_details"][key] = dict(
                changes=[dict(turn="reuse", visible_equal=False, answer_complete=False)]
            )
        quality = confirm._quality(cases)
        self.assertEqual(
            quality["append"],
            dict(eligible=96, different_inputs=0, excluded=0, visible_changes=1, before_answer_complete=0, lost=0),
        )
        self.assertEqual(
            quality["reuse"],
            dict(eligible=94, different_inputs=1, excluded=2, visible_changes=1, before_answer_complete=1, lost=1),
        )
