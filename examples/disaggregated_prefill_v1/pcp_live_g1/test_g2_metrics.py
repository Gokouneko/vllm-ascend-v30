# SPDX-License-Identifier: Apache-2.0
"""Check timing semantics from synthetic SSE traces without running any service."""

from __future__ import annotations

import json
import unittest
from copy import deepcopy

from g2_metrics import compare, summarize


def stream(turn, arrivals, index=0, counts=None):
    send = 100 if turn == "append" else 5
    counts = counts or [1] * len(arrivals)
    return dict(
        turn=turn,
        index=index,
        request_id=f"r-{turn}-{index}",
        prompt_sha256=f"p-{turn}-{index}",
        ok=True,
        n_tokens=sum(counts),
        send_ns=send * 10**6,
        first_ns=arrivals[0] * 10**6,
        last_ns=arrivals[-1] * 10**6,
        done_ns=(arrivals[-1] + 5) * 10**6,
        chunks=[[t * 10**6, n] for t, n in zip(arrivals, counts)],
    )


class TestMixedMetrics(unittest.TestCase):
    def setUp(self):
        self.rows = [
            stream("bg", [20, 81, 122, 127, 137], 1),
            stream("append", [120, 130, 140]),
            stream("bg", [10, 90, 102, 128, 198]),
            stream("reuse", [1000, 2000]),
            stream("prime", [5, 6]),
        ]

    def test_full_gaps_overlap_window_without_clipping(self):
        m = summarize(self.rows)
        self.assertEqual((m["append_ttft_ms"], m["append_tpot_ms"], m["append_tpot_done_ms"]), (20, 10, 12.5))
        self.assertEqual((m["bg_max_gap_ms"], m["bg_append_max_gap_ms"]), (80, 41))
        self.assertEqual((m["bg_tpot_mean_ms"], m["bg_tpot_p95_ms"]), (38.125, 47))
        bg = m["background"][0]
        self.assertEqual((bg["tokens_before_send"], bg["send_gap_ms"], bg["append_max_gap_ms"]), (2, 12, 26))
        self.assertEqual((bg["peak_start_from_send_ms"], bg["peak_end_from_send_ms"]), (2, 28))
        self.assertTrue(m["all_cover_append"] and m["all_single_token_chunks"])

    def test_paired_delta_by_index_not_stream_order(self):
        changed = deepcopy(self.rows)
        changed[2] = stream("bg", [10, 90, 102, 150, 210])
        result = compare(self.rows, changed[::-1])
        self.assertTrue(result["valid"])
        self.assertEqual(result["delta_ms"]["bg_append_max_gap_ms"], 7)
        self.assertEqual([p["delta_ms"]["append_max_gap_ms"] for p in result["pairs"]], [22, 0])
        self.assertEqual(result["delta_ms"]["bg_tpot_mean_ms"], 1.5)
        json.dumps(result, allow_nan=False)

    def test_merged_chunks_keep_visible_gaps_only(self):
        changed = deepcopy(self.rows)
        changed[2] = stream("bg", [10, 90, 128, 198], counts=[1, 1, 2, 1])
        m = summarize(changed)
        self.assertFalse(m["all_single_token_chunks"])
        self.assertIsNone(m["bg_append_max_gap_ms"])
        self.assertEqual(m["background"][0]["append_max_chunk_gap_ms"], 38)
        result = compare(self.rows, changed)
        self.assertTrue(result["valid"])
        self.assertIsNone(result["delta_ms"]["bg_max_gap_ms"])
        self.assertEqual(result["pairs"][0]["delta_ms"]["append_max_chunk_gap_ms"], 12)

    def test_no_delta_for_partial_window_or_unpaired_work(self):
        for replacement in (
            stream("bg", [10, 90, 102, 119, 120]),
            stream("bg", [100, 101, 102, 130, 150]),
            stream("bg", [10, 20, 102, 150]),
            stream("bg", [10, 20, 102, 150, 180], 2),
            dict(self.rows[2], prompt_sha256="different"),
        ):
            changed = deepcopy(self.rows)
            changed[2] = replacement
            with self.subTest(replacement=replacement):
                result = compare(self.rows, changed)
                self.assertFalse(result["valid"])
                self.assertIsNone(result["delta_ms"])
                self.assertFalse(result["pairs"])

    def test_invalid_timestamps_or_duplicate_streams(self):
        for edits in (
            dict(ok=False),
            dict(n_tokens=6),
            dict(done_ns=0),
            dict(first_ns=1),
            dict(index=1),
            dict(chunks=stream("bg", [10, 90, 102, 91, 198])["chunks"]),
        ):
            changed = deepcopy(self.rows)
            changed[2].update(edits)
            with self.subTest(edits=edits), self.assertRaises(ValueError):
                summarize(changed)
