# SPDX-License-Identifier: Apache-2.0
"""Client gap arithmetic for G2.1, including short streams and coalesced SSE events."""

from __future__ import annotations

import json
import unittest
from copy import deepcopy

import g2_metrics
from g21_metrics import compare_metrics, summarize
from test_g2_metrics import stream


class TestG21Metrics(unittest.TestCase):
    def setUp(self):
        self.rows = [
            stream("prime", [6, 8, 15]),
            stream("append", [130, 145, 160]),
            dict(stream("reuse", [355, 385]), send_ns=300_000_000),
            stream("bg", [30, 40, 70, 96, 101, 143, 149, 162, 190, 205, 226]),
            stream("bg", [40, 66, 100, 130, 161, 165, 182], index=1),
        ]

    def test_windows_and_legacy_fields(self):
        original = deepcopy(self.rows)
        summary = summarize(self.rows[::-1])
        self.assertEqual(self.rows, original)
        for key, value in g2_metrics.summarize(self.rows).items():
            if key != "background":
                self.assertEqual(summary[key], value)
        self.assertEqual(summary["prime_to_last_ms"], 10)
        self.assertEqual(summary["reuse_ttft_ms"], 55)
        # Append: send 100, first token 130, [DONE] 165. Retain gaps exactly on boundaries.
        a, b = summary["background"]
        self.assertEqual((a["pre_send_gap_count"], a["pre_send_gap_ms"]), (3, 22))
        self.assertEqual((b["pre_send_gap_count"], b["pre_send_gap_ms"]), (2, 30))
        self.assertEqual((a["append_decode_gap_count"], a["append_decode_gap_ms"]), (2, 9.5))
        self.assertEqual((b["append_decode_gap_count"], b["append_decode_gap_ms"]), (2, 17.5))
        self.assertEqual((a["post_append_gap_count"], a["post_append_gap_ms"]), (2, 18))
        self.assertEqual((b["post_append_gap_count"], b["post_append_gap_ms"]), (1, 17))
        self.assertEqual(summary["bg_pre_send_gap_ms"], 26)
        self.assertEqual(summary["bg_append_decode_gap_ms"], 13.5)
        self.assertEqual(summary["bg_post_append_gap_ms"], 17.5)

    def test_remove_exactly_one_crossing_peak_per_stream(self):
        summary = summarize(self.rows)
        a, b = summary["background"]
        self.assertEqual((a["append_max_gap_ms"], b["append_max_gap_ms"]), (42, 30))
        self.assertAlmostEqual(summary["bg_tpot_without_peak_ms"], (154 / 9 + 112 / 5) / 2)
        self.assertAlmostEqual(summary["bg_peak_share_ms"], (42 / 10 + 30 / 6) / 2)
        self.assertAlmostEqual(
            summary["bg_tpot_mean_ms"], summary["bg_tpot_without_peak_ms"] + summary["bg_peak_excess_ms"]
        )
        # The largest gap overall lies outside TTFT. Two in-window gaps tie, so only one is removed.
        tied = summarize(self.rows[:3] + [stream("bg", [30, 95, 115, 135, 145, 190, 210])])
        self.assertEqual(tied["bg_tpot_without_peak_ms"], 32)
        self.assertEqual(tied["bg_peak_excess_ms"], -2)

    def test_sparse_and_merged_streams_preserve_unknowns(self):
        for replacement in (
            stream("bg", [60, 168]),
            stream("bg", [30, 80, 95, 175, 198], counts=[1, 2, 1, 1, 1]),
        ):
            with self.subTest(chunks=replacement["chunks"]):
                rows = deepcopy(self.rows)
                rows[3] = replacement
                summary = summarize(rows)
                self.assertIsNone(summary["bg_tpot_without_peak_ms"])
                self.assertIsNone(summary["bg_peak_excess_ms"])
                for phase in ("pre_send", "append_decode", "post_append"):
                    self.assertIsNone(summary[f"bg_{phase}_gap_ms"])
                    self.assertEqual(summary["background"][0][f"{phase}_gap_count"], 0)
                    self.assertIsNotNone(summary["background"][1][f"{phase}_gap_ms"])
                json.dumps(summary, allow_nan=False)

    def test_delta_and_target_validation(self):
        base = summarize(self.rows)
        changed = deepcopy(self.rows)
        changed[2]["send_ns"] -= 4_000_000
        changed[3] = stream("bg", [30, 40, 70, 96, 101, 143, 149, 162])
        delta = compare_metrics(base, summarize(changed))
        self.assertEqual(delta["reuse_ttft_ms"], 4)
        self.assertIsNone(delta["bg_post_append_gap_ms"])
        self.assertEqual(delta["bg_pre_send_gap_ms"], 0)
        self.assertEqual(set(delta), {key for key in base if key.endswith("_ms")})
        for rows in (self.rows[1:], self.rows + [self.rows[2]], [dict(self.rows[0], ok=False)] + self.rows[1:]):
            with self.assertRaises(ValueError):
                summarize(rows)
