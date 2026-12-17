# SPDX-License-Identifier: Apache-2.0
"""G3 load-point summaries retain pairing, trial order and evidence coverage."""

from __future__ import annotations

import json
import unittest
from copy import deepcopy

from g3_metrics import step_timing, summarize_cell, timing_pairs
from g22_metrics import summarize
from g22_plan import trials
from test_g2_metrics import stream


def fixture(pairs=4):
    rows = [
        stream("prime", [6, 8, 15]),
        stream("append", [130, 145, 160]),
        stream("reuse", [1010, 1020]),
        stream("bg", [70, 80, 90, 100, *range(145, 456, 10), 901]),
    ]
    base = summarize(rows)
    runs = trials(pairs)
    # The calibration pair has large outliers. Formal pairs alternate B1/C and C/B1 order.
    for row, peak in zip(runs, [1000, 2000, 20, 18, 70, 90, 45, 20, 94, 95]):
        metrics = dict(base, bg_append_max_gap_ms=peak, append_ttft_ms=peak + 5, d_mixed_ms=peak, d_exchange_ms=0)
        row.update(index=row["index"] + 42, cell=7, suffix=2048, background=1, metrics=metrics)
    return runs


class TestStepTiming(unittest.TestCase):
    def setUp(self):
        self.worker = dict(mixed_start_ns=50_000_000, mixed_ms=64, decode_lengths=[320, 284])
        self.bg = [
            dict(index=0, chunks=[[20_000_000, 1], [120_000_000, 1]]),
            dict(index=1, chunks=[[40_000_000, 1], [160_000_000, 1]]),
        ]

    def test_longest_gap_keeps_one_stream_for_both_edges(self):
        timing = step_timing(self.bg, self.worker)
        self.assertEqual(timing["decode_tokens"], 604)
        self.assertEqual(timing["max_age_ms"], 30)
        self.assertEqual(timing["forward_ms"], 64)
        self.assertEqual(timing["longest_covering_gap"], dict(stream=1, age_ms=10, tail_ms=46, itl_ms=120))

    def test_boundary_arrivals_and_missing_evidence(self):
        self.bg[0]["chunks"] = [[50_000_000, 1], [114_000_000, 1]]
        self.assertEqual(step_timing(self.bg[:1], self.worker)["longest_covering_gap"]["itl_ms"], 64)
        self.bg[0]["chunks"].insert(1, [62_000_000, 1])
        timing = step_timing(self.bg, self.worker)
        self.assertEqual(timing["streams_with_arrival_during_forward"], 1)
        self.assertIsNone(timing["longest_covering_gap"])
        self.bg[1]["chunks"][0][1] = 2
        self.assertIsNone(step_timing(self.bg, self.worker)["max_age_ms"])
        self.bg[0]["chunks"].pop()
        with self.assertRaisesRegex(ValueError, "span"):
            step_timing(self.bg, self.worker)

    def test_paired_order_and_partial_coverage(self):
        runs = trials(2)
        for row in runs[2:]:
            self.bg[1]["chunks"][-1][0] = (160 if row["mode"] == "B1" else 150) * 1_000_000
            row["timing"] = step_timing(self.bg, self.worker)
        timings = timing_pairs(runs)
        self.assertEqual(timings["itl_deltas_ms"], [-10, -10])
        self.assertEqual(timings["median_delta_ms"], -10)
        runs[4]["timing"]["longest_covering_gap"] = None
        timings = timing_pairs(runs)
        self.assertEqual(timings["valid_pairs"], 1)
        self.assertEqual(timings["itl_deltas_ms"], [-10, None])
        self.assertIsNone(timings["median_delta_ms"])


class TestG3Metrics(unittest.TestCase):
    def test_raw_arm_medians_and_paired_differences(self):
        runs = fixture()
        saved = deepcopy(runs)
        result = summarize_cell(runs)
        self.assertEqual(runs, saved)
        self.assertEqual(result["pair_orders"], ["B1_C", "C_B1"] * 2)
        self.assertEqual(result["pair_count"], 4)
        key = "bg_append_max_gap_ms"
        self.assertEqual(result["pair_deltas_ms"][key], [-2, -20, -25, -1])
        self.assertEqual(result["by_order"]["B1_C"][key], -13.5)
        self.assertEqual(result["by_order"]["C_B1"][key], -10.5)
        self.assertEqual(
            result["summary"][key],
            dict(valid_pairs=4, c_wins=4, median_ms=-11, min_ms=-25, max_ms=-1, b1_median_ms=67.5, c_median_ms=45),
        )
        self.assertTrue(result["peak_and_ttft_all_lower"])
        self.assertFalse(result["tpot_all_lower"])
        self.assertEqual(result["summary"]["bg_tpot_mean_ms"]["c_wins"], 0)
        json.dumps(result, allow_nan=False)

    def test_missing_observation_keeps_pair_positions_and_suppresses_only_affected_groups(self):
        runs = fixture()
        key = "bg_append_max_gap_ms"
        runs[4]["metrics"][key] = None
        result = summarize_cell(runs)
        self.assertEqual(result["pair_deltas_ms"][key], [-2, None, -25, -1])
        self.assertIsNone(result["by_order"]["C_B1"][key])
        self.assertEqual(result["by_order"]["B1_C"][key], -13.5)
        self.assertIsNone(result["peak_and_ttft_all_lower"])
        self.assertEqual(result["summary"][key]["valid_pairs"], 3)
        self.assertEqual(result["summary"][key]["b1_median_ms"], 67.5)
        for field in ("c_median_ms", "median_ms", "min_ms", "max_ms", "c_wins"):
            self.assertIsNone(result["summary"][key][field])

    def test_two_pairs_separate_tpot_and_ttft(self):
        runs = fixture(2)
        for r in runs[2:]:
            if r["mode"] == "C":
                r["metrics"]["bg_tpot_mean_ms"] -= 1
        runs[3]["metrics"]["append_ttft_ms"] = runs[2]["metrics"]["append_ttft_ms"]
        result = summarize_cell(runs)
        self.assertFalse(result["peak_and_ttft_all_lower"])
        self.assertTrue(result["tpot_all_lower"])
        self.assertEqual(result["pair_deltas_ms"]["append_ttft_ms"], [0, -20])

    def test_reject_mixed_cells_or_bad_trial_order(self):
        for field, value in (("index", 42), ("mode", "B1"), ("cell", 6), ("suffix", 1024), ("background", 8)):
            runs = fixture(2)
            runs[3][field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                summarize_cell(runs)
        with self.assertRaises(ValueError):
            summarize_cell(fixture()[:-1])
