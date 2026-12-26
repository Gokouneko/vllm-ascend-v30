# SPDX-License-Identifier: Apache-2.0
"""Test held-out activation decisions using paired synthetic observations."""

import unittest
from itertools import product

import g531_policy as policy
from g5_sweeps import LENGTHS, TRIGGER_LOADS
from g513_verify import MATCHED


def _grid():
    # Ready KV always helps. Charging for preparation creates a different break-even at each load.
    def row(i, n, load):
        threshold = {4: 4096, 8: 3072, 16: 2048}[load]
        delta = dict.fromkeys(policy.METRICS, -1)
        delta["warm_plus_ttft_ms"] = -1 if n >= threshold else 1
        return dict(iteration=i, suffix=n, background=load, delta=delta)

    return [row(i, n, load) for i, n, load, _ in product(policy.FOLDS, LENGTHS, TRIGGER_LOADS, (4, 7))]


class TestG531Policy(unittest.TestCase):
    def test_thresholds_and_zero_delta_for_local(self):
        rows = _grid()
        ready = policy._validate(rows, "append_ttft_ms")
        self.assertEqual(ready["fit_all"]["length_only"], 2048)
        self.assertEqual(ready["scores"]["by_load"]["enabled"], 108)
        paid = policy._validate(rows, "warm_plus_ttft_ms")
        self.assertEqual(paid["fit_all"], dict(length_only=3072, by_load={"4": 4096, "8": 3072, "16": 2048}))
        diff = paid["by_load_minus_length_only"]
        self.assertEqual(diff["overall"]["changed"], 24)
        self.assertEqual(diff["by_background"]["8"]["changed"], 0)
        self.assertEqual(diff["by_fold"]["2"]["changed"], 4)
        self.assertAlmostEqual(diff["overall"]["timing"]["warm_plus_ttft_ms"]["mean_delta"], -24 / 108)
        self.assertAlmostEqual(diff["overall"]["timing"]["bg_tpot_mean_ms"]["mean_delta"], 0)
        self.assertEqual(paid["scores"]["off"]["timing"]["warm_plus_ttft_ms"]["mean_delta"], 0)
        self.assertEqual(paid["scores"]["length_only"], paid["scores"]["from_3072"])
        charged = paid["scores"]["by_load"]["timing"]["warm_plus_ttft_ms"]
        self.assertEqual((charged["faster"], charged["slower"], charged["n"]), (72, 0, 108))
        self.assertAlmostEqual(charged["mean_delta"], -72 / 108)

    def test_no_peeking_at_held_out_iteration(self):
        rows = _grid()
        for row in rows:
            if row["suffix"] == 4096:
                row["delta"]["bg_tpot_mean_ms"] = -1 if row["iteration"] <= 3 else 1
        first = policy._validate(rows, "append_ttft_ms")
        for row in rows:
            if row["iteration"] == 1:
                row["delta"]["bg_tpot_mean_ms"] = -50
        second = policy._validate(rows, "append_ttft_ms")
        self.assertEqual(first["folds"][0], second["folds"][0])
        self.assertIsNone(second["folds"][0]["length_only"])
        self.assertEqual(first["folds"][5]["length_only"], 2048)
        self.assertEqual(first["scores"]["by_load"]["timing"]["bg_tpot_mean_ms"]["slower"], 3 * 3 * 2)

    def test_no_passing_over_longer_regression_or_missing_measurements(self):
        rows = _grid()
        for row in rows:
            if row["suffix"] == 3072:
                row["delta"]["full_adjusted_tpot_ms"] = 0
        result = policy._validate(rows, "append_ttft_ms")
        self.assertEqual(result["fit_all"]["length_only"], 4096)
        rows[-1]["delta"]["bg_append_max_gap_ms"] = None
        result = policy._validate(rows, "append_ttft_ms")
        self.assertIsNone(result["fit_all"]["length_only"])
        self.assertEqual(result["excluded"], 1)
        for score in result["scores"].values():
            self.assertEqual(score["timing"]["append_ttft_ms"]["n"], 107)
        for row in rows:
            row["delta"]["full_adjusted_tpot_ms"] = None
        empty = policy._validate(rows, "append_ttft_ms")
        self.assertEqual(empty["scored"], 0)
        self.assertIsNone(empty["scores"]["off"]["timing"]["bg_tpot_mean_ms"]["mean_delta"])

    def test_changed_input_is_excluded_from_every_rule(self):
        cases = []
        for i, row in enumerate(_grid()):
            cases.append(
                dict(
                    **row,
                    arms={
                        f"{name}{rep}": dict(timing=dict.fromkeys(policy.METRICS, value))
                        for name, value in (("native", 8), ("pcp", 7))
                        for rep in (1, 2)
                    },
                    comparisons={
                        f"{a}_vs_{b}": dict(same_inputs=dict(append=bool(i) or a != "native1")) for a, b in MATCHED
                    },
                )
            )
        report = policy.evaluate(cases)
        for cost in policy.COSTS:
            self.assertEqual(report[cost]["scored"], 107)
            self.assertEqual(report[cost]["scores"]["from_2048"]["enabled"], 107)
            self.assertEqual(report[cost]["scores"]["off"]["enabled"], 0)
