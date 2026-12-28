# SPDX-License-Identifier: Apache-2.0
"""Exercise the three paired contrasts without an accelerator or model."""

import json
import unittest
from itertools import product

from g534_plan import ORDERS
from g534_stats import ADJUSTED, PAIRS, PRE, TPOT, summarize


def _arm(slot, seed):
    result = dict(correct=dict(append=True, reuse=True), reuse_leaked=False)
    if slot == "audit":
        return result  # Deliberately has no timing data.
    base, pre, ttft, charged = dict(native=(10, 9, 40, 41), warm=(11, 10, 40, 49), pcp=(8, 11, 23, 32))[slot[:-1]]
    tpot = base + (-1 if slot.endswith("1") else 1)
    result.update(
        append_prompt_sha256=str(seed),
        timing=dict(
            bg_tpot_mean_ms=tpot,
            bg_pre16_ms=pre,
            full_adjusted_tpot_ms=tpot - pre,
            bg_peak_mean_ms=ttft - 4,
            bg_post_mean_ms=pre,
            append_ttft_ms=ttft,
            warm_plus_ttft_ms=charged,
        ),
    )
    return result


def _grid():
    cases = []
    for load, owner, i in product((4, 16), (4, 7), range(6)):
        slots = tuple(ORDERS)[i]
        seed = 100 + i
        comparisons = {
            f"{x}_vs_{y}": dict(
                same_inputs=dict(append=True, reuse=True),
                eligible=dict(append=True, reuse=True),
                same_outputs=True,
                first_changes=[],
            )
            for x, y in PAIRS
        }
        cases.append(
            dict(
                background=load,
                owner=owner,
                iteration=i + 1,
                suffix=4096,
                seed=seed,
                order=ORDERS[slots],
                arms={slot: _arm(slot, seed) for slot in (*slots, "audit")},
                comparisons=comparisons,
            )
        )
    return cases


class TestG534Stats(unittest.TestCase):
    def test_mirrored_repeats_and_negative_control(self):
        report = summarize(_grid(), "G534")
        self.assertEqual(report["status"], "G534_REVIEW")
        self.assertEqual(report["review_reasons"], ["diagnostic_only"])
        json.dumps(report, allow_nan=False)
        for block in report["by_background"].values():
            self.assertEqual(block["cases"], 12)
            self.assertEqual(set(block["by_owner"]), {"4", "7"})
            t = block["timing"][TPOT]
            self.assertEqual(t["n"], 6)
            self.assertEqual(t["median_ms"], dict(A=10, B=11, C=8))
            self.assertEqual(t["repeat_abs_median_ms"], dict(A=2, B=2, C=2))
            self.assertEqual({k: v["mean"] for k, v in t["delta_ms"].items()}, {"B-A": 1, "C-B": -3, "C-A": -2})
            self.assertEqual(t["delta_ms"]["C-B"]["faster_twice"], 6)
            self.assertEqual(block["timing"]["warm_plus_ttft_ms"]["mean_ms"], dict(A=41, B=49, C=32))
            control = block["negative_control"]
            self.assertEqual(control["pre16_delta_ms"]["median"], 1)
            self.assertEqual(control["adjusted_delta_ms"]["median"], -4)

    def test_match_seed_before_median_and_keep_disagreement_between_owners(self):
        cases = _grid()
        for row in cases:
            i = row["iteration"]
            for j in (1, 2):
                row["arms"][f"native{j}"]["timing"][TPOT] = 10 * i
                row["arms"][f"warm{j}"]["timing"][TPOT] = 80 if i == 1 else 10 * i + 4
        cases[0]["arms"]["pcp2"]["timing"][TPOT] = 90
        block = summarize(cases)["by_background"]["4"]
        delta = block["timing"][TPOT]["delta_ms"]
        self.assertEqual((delta["B-A"]["mean"], delta["B-A"]["median"]), (15, 4))
        self.assertEqual(delta["C-B"]["faster"], 6)
        self.assertEqual(delta["C-B"]["faster_twice"], 5)
        self.assertEqual(block["by_owner"]["7"]["timing"][TPOT]["delta_ms"]["C-B"]["faster_twice"], 6)

    def test_same_input_within_and_across_owners_and_missing_window(self):
        cases = _grid()
        cases[0]["comparisons"]["warm2_vs_pcp2"]["same_inputs"]["append"] = False
        for slot, arm in cases[1]["arms"].items():
            if slot != "audit":
                arm["append_prompt_sha256"] = "other-prime-output"
        cases[2]["arms"]["pcp1"]["timing"].update({PRE: None, ADJUSTED: None})
        report = summarize(cases)
        block = report["by_background"]["4"]
        self.assertEqual(block["mismatched_seeds"], [100])
        self.assertEqual(block["cross_owner_mismatch_seeds"], [101])
        self.assertIn("bg4_cross_owner_append_prompt_changed", report["review_reasons"])
        self.assertEqual(block["timing"][TPOT]["n"], 4)
        self.assertEqual(block["negative_control"]["n"], 3)
        self.assertEqual(block["by_owner"]["4"]["timing"][TPOT]["n"], 5)
        self.assertEqual(block["by_owner"]["7"]["timing"][TPOT]["n"], 6)
        self.assertEqual(report["by_background"]["16"]["timing"][TPOT]["n"], 6)

    def test_audit_changes_and_ineligible_reuse_survive_timing_exclusion(self):
        cases = _grid()
        cases[0]["arms"]["pcp1"]["correct"]["append"] = False
        cases[0]["arms"]["warm2"]["reuse_leaked"] = True
        cases[0]["comparisons"]["native1_vs_native2"]["same_inputs"]["append"] = False
        cases[0]["comparisons"]["audit_vs_pcp1"].update(
            same_outputs=False, first_changes=[dict(turn="bg"), dict(turn="bg"), dict(turn="append")]
        )
        cases[1]["comparisons"]["warm1_vs_pcp1"]["same_inputs"]["reuse"] = False
        report = summarize(cases)
        block = report["by_background"]["4"]
        self.assertEqual(block["timing"][TPOT]["n"], 5)
        pairs = block["pairs"]
        self.assertEqual(pairs["audit_vs_pcp1"]["changed"], {"bg": 1, "append": 1})
        self.assertEqual(pairs["warm1_vs_pcp1"]["quality"]["append"]["lost"], 1)
        self.assertEqual(pairs["warm1_vs_pcp1"]["quality"]["reuse"]["excluded"], 1)
        self.assertEqual(pairs["warm2_vs_pcp2"]["quality"]["reuse"]["excluded"], 1)
        self.assertIn("bg4_audit_vs_pcp1_trajectory_changed", report["review_reasons"])
        self.assertIn("bg4_warm2_vs_pcp2_reuse_leaked", report["review_reasons"])

    def test_bad_design_and_all_missing(self):
        for field, value in (("order", tuple(ORDERS.values())[1]), ("seed", 105), ("suffix", 2048)):
            cases = _grid()
            cases[0][field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                summarize(cases)
        cases = _grid()
        for c in cases:
            c["arms"]["warm2"]["timing"][PRE] = None
        result = summarize(cases)["by_background"]["4"]
        self.assertEqual(result["negative_control"]["n"], 0)
        self.assertIsNone(result["timing"][PRE]["mean_ms"]["B"])
        json.dumps(result, allow_nan=False)


if __name__ == "__main__":
    unittest.main()
