# SPDX-License-Identifier: Apache-2.0
"""Offline G5.28 checks with repeated tokens and reordered decoder slots."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import review_g528 as review


def _row(times):
    times = [v * 1_000_000 for v in times]
    return dict(
        ok=True,
        send_ns=0,
        first_ns=times[0],
        last_ns=times[-1],
        done_ns=times[-1],
        prompt_tokens=10,
        chunks=[[v, 1] for v in times],
        output_ids=[9] * len(times),
        n_tokens=len(times),
    )


def _step(ready, *positions):
    return dict(
        decode_lengths=[10 + p for p in positions],
        decode_ids=[9] * len(positions),
        top1=[9] * len(positions),
        g516=dict(logits_ready_ns=ready * 1_000_000),
    )


def _arm(before=0, prior=None):
    return dict(aligned_streams=before, timing=dict(bg_pre16_ms=10, mixed_gap_excess_ms=prior))


class TestG528(unittest.TestCase):
    def setUp(self):
        self.turns = dict(
            append=dict(send_ns=25_000_000), bg=[_row([10, 20, 30, 60, 100]), _row([10, 20, 50, 80, 110])]
        )

    def test_clock_propagation_and_boundary(self):
        # At t=50 stream 0 cannot own slot p=2. Stream 1 must own it even though p=3 also fits.
        step = _step(50, 3, 2)
        self.assertEqual(review._starts(self.turns, [step]), [{3}, {2}])
        gap = review._gap(self.turns, [step], _arm())
        self.assertEqual((gap["after"], gap["low_ms"], gap["high_ms"]), (2, 20, 20))
        with self.assertRaisesRegex(ValueError, "Unmatched"):
            review._starts(self.turns, [_step(51, 2, 3)])

    def test_second_step_only_resolves_start_and_can_reorder(self):
        # A late first arrival is valid even after the second logits become available.
        self.turns["bg"][1] = _row([10, 20, 85, 95, 105])
        first, second = _step(30, 2, 3), _step(80, 4, 3)
        self.assertEqual(review._starts(self.turns, [first]), [{2, 3}, {2, 3}])
        self.assertEqual(review._starts(self.turns, [first, second]), [{3}, {2}])
        gap = review._gap(self.turns, [first, second], _arm())
        self.assertEqual(gap["low_ms"], ((100 - 30) + (95 - 20)) / 2 - 20)

    def test_identical_slots_and_preservation(self):
        step = _step(30, 2, 2)
        gap = review._gap(self.turns, [step], _arm(2, 10))
        self.assertTrue(gap["old_exact"])
        with self.assertRaisesRegex(ValueError, "Previously measured"):
            review._gap(self.turns, [step], _arm(2, 42))

    def test_bounds_without_selecting_the_largest_gap(self):
        self.turns["bg"][1] = _row([10, 20, 50, 70, 110])
        gap = review._gap(self.turns, [_step(30, 2, 3)], _arm())
        self.assertEqual((gap["after"], gap["low_ms"], gap["high_ms"]), (0, 5, 20))

    def test_merged_chunk_not_interpolated(self):
        self.turns["bg"][0]["chunks"][:2] = [[10_000_000, 2]]
        self.assertIsNone(review._gap(self.turns, [_step(30, 2, 3)], _arm()))
        self.assertIsNone(review._delta({}, None))

    def test_paired_bounds_and_baselines(self):
        a = dict(streams=16, after=16, old_exact=True, pre_ms=30, low_ms=82, high_ms=82)
        b = dict(a, pre_ms=34, low_ms=75, high_ms=75)
        win = review._delta(a, b)
        other = review._delta(
            dict(a, low_ms=77, after=14, old_exact=False), dict(b, high_ms=80, after=13, old_exact=False)
        )
        self.assertEqual((other["low_ms"], other["high_ms"]), (-7, 3))
        stats = review._stats([[win, win], [win, other], [win, None]])
        self.assertEqual((stats["old_exact_groups"], stats["bounded_groups"], stats["exact_pairs"]), (1, 2, 4))
        self.assertEqual(stats["own"]["median_bounds_ms"], [-7, -4.5])
        self.assertEqual(stats["own"]["definite_wins"], 2)
        self.assertEqual(stats["common_mean"]["exact_median_ms"], -1)
        self.assertEqual(stats["common_single"]["exact_median_ms"], 1)
        self.assertIsNone(review._stats([[None, None]])["own"]["median_bounds_ms"])

    def test_wrong_stage_or_stale_evidence_and_output_conflict(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "summary.json"
            path.write_text(json.dumps(dict(status="G526_PASS")))
            with self.assertRaisesRegex(ValueError, "G5.27"):
                review.review(root)
            path.write_text(json.dumps(dict(status="G527_REVIEW", review_reasons=[])))
            with (
                patch.object(review.g526_verify, "verify", return_value={}),
                self.assertRaisesRegex(ValueError, "evidence differs"),
            ):
                review.review(root)
            review._save(path, path.read_bytes())
            with self.assertRaisesRegex(ValueError, "overwrite"):
                review._save(path, b"different")
