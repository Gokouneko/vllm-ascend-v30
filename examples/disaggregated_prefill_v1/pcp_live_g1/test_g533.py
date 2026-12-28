# SPDX-License-Identifier: Apache-2.0
"""Check paired TPOT and the cost of preparing KV before the append is known."""

import unittest
from itertools import product

from review_g533 import PAIRS, reduce_summary


def _arm(tpot, warm, ttft):
    return dict(
        timing=dict(
            bg_tpot_mean_ms=tpot,
            bg_pre16_ms=9,
            full_adjusted_tpot_ms=tpot - 9,
            append_ttft_ms=ttft,
            warm_ms=warm,
            warm_plus_ttft_ms=warm + ttft,
            bg_append_max_gap_ms=50,
        )
    )


def _summary():
    cases = []
    for owner, iteration, length, load in product((4, 7), range(1, 7), (2560, 3072, 3584, 4096), (4, 16)):
        arms = {}
        for i in (1, 2):
            arms[f"native{i}"] = _arm(10, 2, 40)
            arms[f"pcp{i}"] = _arm(8, 8, 24) if length >= 3072 else _arm(12, 8, 34)
        cases.append(
            dict(
                owner=owner,
                iteration=iteration,
                seed=29886 + iteration + (34 if owner == 4 else 0),
                suffix=length,
                background=load,
                order="ABBA" if iteration % 2 else "BAAB",
                arms=arms,
                comparisons={pair: dict(same_inputs=dict(append=True)) for pair in PAIRS},
            )
        )
    return dict(status="G532_PASS", trials=529, cases=cases)


def _cell(result):
    return next(c for c in result["cells"] if c["suffix"] == 3072 and c["background"] == 4)


class TestG533(unittest.TestCase):
    def test_repeat_pairing_and_cost_of_preparing_every_request(self):
        source = _summary()
        arms = source["cases"][2]["arms"]
        arms.update(pcp1=_arm(11, 8, 24), pcp2=_arm(5, 8, 24))
        result = reduce_summary(source)
        self.assertEqual(len(result["cells"]), 8)
        cell = _cell(result)
        self.assertEqual((cell["n"], cell["faster"], cell["twice"]), (12, 12, 11))
        self.assertEqual((cell["local_tpot_ms"], cell["pcp_tpot_ms"]), (10, 8))
        self.assertEqual((cell["delta_tpot_ms"], cell["pct_tpot"]), (-2, -20))
        policy = result["policy"]
        self.assertEqual((policy["scored"], policy["enabled"]), (96, 72))
        self.assertEqual((policy["local_tpot_ms"], policy["selected_tpot_ms"]), (10, 8.5))
        # All requests cost 6 ms more to prepare, but only 3/4 recover 16 ms during the append.
        self.assertAlmostEqual(policy["charged_ms"], (6 - 16) * 0.75)
        self.assertAlmostEqual(policy["all_prepared_ms"], 6 - 16 * 0.75)
        self.assertAlmostEqual(policy["break_even_fraction"], 6 / (16 * 0.75))

    def test_bad_pair_and_missing_baseline_excluded_from_policy(self):
        source = _summary()
        source["status"] = "G532_REVIEW"
        source["cases"][2]["comparisons"]["native2_vs_pcp2"]["same_inputs"]["append"] = False
        source["cases"][0]["arms"]["pcp1"]["timing"].update(bg_pre16_ms=None, full_adjusted_tpot_ms=None)
        result = reduce_summary(source)
        self.assertEqual(_cell(result)["n"], 11)
        policy = result["policy"]
        self.assertEqual((policy["scored"], policy["enabled"]), (94, 71))
        self.assertAlmostEqual(policy["charged_ms"], -10 * 71 / 94)
        self.assertAlmostEqual(policy["all_prepared_ms"], 6 - 16 * 71 / 94)

    def test_no_break_even_without_ttft_savings(self):
        source = _summary()
        for case in source["cases"]:
            case["arms"].update(pcp1=_arm(8, 8, 40), pcp2=_arm(8, 8, 40))
        policy = reduce_summary(source)["policy"]
        self.assertIsNone(policy["break_even_fraction"])
        self.assertEqual(policy["all_prepared_ms"], 6)

    def test_preparation_for_skipped_lengths_can_exceed_all_possible_savings(self):
        source = _summary()
        for case in source["cases"]:
            if case["suffix"] == 2560:
                case["arms"].update(pcp1=_arm(12, 40, 34), pcp2=_arm(12, 40, 34))
        policy = reduce_summary(source)["policy"]
        self.assertAlmostEqual(policy["charged_ms"], -7.5)
        self.assertAlmostEqual(policy["all_prepared_ms"], 2)
        self.assertAlmostEqual(policy["break_even_fraction"], 14 / 12)

    def test_reject_duplicate_cell_or_inconsistent_timing(self):
        source = _summary()
        source["cases"][0] = source["cases"][1]
        with self.assertRaises(ValueError):
            reduce_summary(source)
        for metric in ("full_adjusted_tpot_ms", "warm_plus_ttft_ms"):
            source = _summary()
            source["cases"][-1]["arms"]["native1"]["timing"][metric] += 1
            with self.subTest(metric=metric), self.assertRaises(ValueError):
                reduce_summary(source)
