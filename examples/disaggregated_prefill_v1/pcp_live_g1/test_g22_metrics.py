# SPDX-License-Identifier: Apache-2.0
"""Fixed-window token timings and paired order checks without accelerator dependencies."""

from __future__ import annotations

import json
import unittest
from copy import deepcopy

from g22_metrics import aggregate, summarize
from g22_plan import trials
from test_g2_metrics import stream


class TestG22Metrics(unittest.TestCase):
    def setUp(self):
        self.rows = [
            stream("prime", [6, 8, 15]),
            stream("append", [130, 145, 160]),
            dict(stream("reuse", [1010, 1020]), send_ns=1000_000_000),
            stream("bg", [70, 80, 90, 100, *range(145, 456, 10), 901]),
            stream("bg", [56, 76, 96, *range(136, 757, 20)], index=1),
        ]

    def test_anchor_and_stream_specific_reference(self):
        # Send at 100. Count 32 gaps from 100 to 455 and 96 to 756, excluding the late 901 outlier.
        original = deepcopy(self.rows)
        stats = summarize(self.rows[::-1])
        self.assertEqual(self.rows, original)
        a, b = stats["background"]
        self.assertEqual(a["first32_gap_ms"], 355 / 32)
        self.assertEqual(b["first32_gap_ms"], 660 / 32)
        self.assertEqual(stats["bg_first32_gap_ms"], 1015 / 64)
        self.assertEqual(stats["bg_first32_minus_pre_ms"], 1015 / 64 - 15)
        self.assertEqual((a["peak_minus_pre_ms"], b["peak_minus_pre_ms"]), (35, 20))
        self.assertEqual(stats["bg_peak_minus_pre_ms"], 27.5)
        self.assertAlmostEqual(stats["bg_tpot_minus_pre_ms"], stats["bg_tpot_mean_ms"] - 15)

    def test_missing_intervals_never_reweight_the_cohort(self):
        for merged in (True, False):
            with self.subTest(merged=merged):
                times = [56, 76, 96, *range(136, 737, 20)]
                counts = [1] * len(times)
                if merged:
                    counts[4] = 2
                stats = summarize(self.rows[:-1] + [stream("bg", times, index=1, counts=counts)])
                self.assertIsNone(stats["bg_first32_gap_ms"])
                self.assertIsNone(stats["bg_first32_minus_pre_ms"])
                self.assertIsNotNone(stats["background"][0]["first32_gap_ms"])
                self.assertEqual(stats["bg_peak_minus_pre_ms"] is None, merged)
                self.assertEqual(stats["bg_tpot_minus_pre_ms"] is None, merged)

    def trial_summaries(self):
        metrics = summarize(self.rows)
        runs = trials(4)
        for run, value in zip(runs[2:], [20, 20, 10, 21, 7, 9, 12, 16]):
            run["metrics"] = dict(metrics, d_mixed_ms=value, d_exchange_ms=0)
        return runs

    def test_pair_deltas_keep_sign_in_both_orders_and_exclude_calibration(self):
        result = aggregate(self.trial_summaries())
        key = "d_mixed_ms"
        self.assertEqual([row["delta_ms"][key] for row in result["pairs"]], [0, -11, 2, -4])
        self.assertEqual(result["summary"][key], dict(valid_pairs=4, median_ms=-2, min_ms=-11, max_ms=2, c_wins=2))
        self.assertEqual(result["by_order"]["B1_C"]["summary"][key]["c_wins"], 0)
        self.assertEqual(result["by_order"]["C_B1"]["summary"][key]["median_ms"], -7.5)

    def test_incomplete_metric_suppresses_only_affected_groups(self):
        runs = self.trial_summaries()
        key = "bg_post_append_gap_ms"
        runs[2]["metrics"][key] = None
        result = aggregate(runs)
        self.assertEqual(result["summary"][key]["valid_pairs"], 3)
        self.assertIsNone(result["summary"][key]["median_ms"])
        self.assertIsNone(result["by_order"]["B1_C"]["summary"][key]["c_wins"])
        self.assertEqual(result["by_order"]["C_B1"]["summary"][key]["median_ms"], 0)
        self.assertEqual(result["summary"]["d_mixed_ms"]["c_wins"], 2)
        json.dumps(result, allow_nan=False)
        with self.assertRaises(ValueError):
            aggregate(runs[:-1])
        runs[2], runs[3] = runs[3], runs[2]
        with self.assertRaisesRegex(ValueError, "order"):
            aggregate(runs)
