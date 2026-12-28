# SPDX-License-Identifier: Apache-2.0
"""Verify the partition of all 127 background inter-token intervals around a single append."""

import json
import tempfile
import unittest
from itertools import accumulate
from pathlib import Path

from g533_windows import review, split_stream

MS = 1_000_000
COUNTS = dict(first12=12, pre16=16, peak=1, event_other15=15, next32=32, last16=16, remainder35=35)


def _stream(gaps):
    times = list(accumulate((gap * MS for gap in gaps), initial=5 * MS))
    row = dict(ok=True, n_tokens=len(times), first_ns=times[0], last_ns=times[-1], chunks=[[t, 1] for t in times])
    return row, times


class TestG533Windows(unittest.TestCase):
    def test_full_gap_weights_and_two_disjoint_remainders(self):
        # At j=40 the remainder has 12 leading and 23 trailing gaps.
        gaps = [1] * 12 + [2] * 12 + [3] * 16 + [4, 5, 13, 6] + [7] * 12 + [8] * 32 + [9] * 23 + [10] * 16
        row, t = _stream(gaps)
        # Only the first nanosecond of the longest gap overlaps the request.
        parts = split_stream(row, t[40] + MS, t[42] + 1)
        self.assertEqual(set(parts), set(COUNTS))
        self.assertEqual((parts["first12"], parts["pre16"], parts["peak"]), (1, 3, 13))
        self.assertEqual((parts["next32"], parts["last16"]), (8, 10))
        self.assertAlmostEqual(parts["event_other15"], (4 + 5 + 6 + 7 * 12) / 15)
        self.assertAlmostEqual(parts["remainder35"], (2 * 12 + 9 * 23) / 35)
        self.assertAlmostEqual(sum(parts[k] * n for k, n in COUNTS.items()), (t[-1] - t[0]) / MS)

    def test_half_open_overlap_excludes_touching_gaps(self):
        gaps = [1] * 127
        gaps[39:44] = [90, 2, 7, 7, 80]
        row, t = _stream(gaps)
        parts = split_stream(row, t[40], t[43])
        self.assertEqual(parts["peak"], 7)
        self.assertAlmostEqual(parts["pre16"], (15 + 90) / 16)
        self.assertAlmostEqual(parts["event_other15"], (2 + 7 + 80 + 12) / 15)
        self.assertEqual(split_stream(row, t[40] + 1, t[40] + 2)["peak"], 2)

    def test_exact_window_limits(self):
        for j in (28, 63):
            gaps = [1] * 127
            gaps[j + 15] = 25
            row, t = _stream(gaps)
            with self.subTest(j=j):
                parts = split_stream(row, t[j], t[j + 16])
                self.assertEqual(parts, {k: 25 if k == "peak" else 1 for k in COUNTS})

    def test_incomplete_windows_or_inverted_append(self):
        row, t = _stream([1] * 127)
        for send, first in (
            (t[27] + MS - 1, t[28]),
            (t[64], t[65]),
            (t[40], t[56] + 1),
            (t[40], t[40]),
            (t[40], t[39]),
            (t[0] - 1, t[1]),
            (t[-1], t[-1] + 1),
        ):
            with self.subTest(send=send, first=first), self.assertRaises(ValueError):
                split_stream(row, send, first)

    def test_incomplete_merged_or_malformed_stream(self):
        row, t = _stream([1] * 127)
        # A merge outside the event window still prevents a complete 127-gap partition.
        merged = [[t[0], 1], [t[2], 2], *row["chunks"][3:]]
        for bad in (
            dict(row, ok=False),
            dict(row, n_tokens=127),
            dict(row, chunks=merged),
            dict(row, chunks=row["chunks"][:-1]),
            dict(row, first_ns=t[0] + 1),
            dict(row, last_ns=t[-1] - 1),
            dict(row, chunks=[*row["chunks"][:20], [t[18], 1], *row["chunks"][21:]]),
        ):
            with self.subTest(ok=bad["ok"], count=len(bad["chunks"])), self.assertRaises(ValueError):
                split_stream(bad, t[40], t[41])

    def test_review_paired_windows_and_wrong_source(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            case = dict(owner=7, seed=29887, suffix=3072, background=4, order="ABBA", arms={})
            for i, slot in enumerate(("native1", "pcp1", "pcp2", "native2")):
                local = slot.startswith("native")
                mode = "B1" if local else "C"
                folder = root / f"{i:03d}-d7-u3072-{mode}"
                folder.mkdir()
                peak = 21 if local else 11
                gaps = [1] * 127
                gaps[32] = peak
                bg, t = _stream(gaps)
                rows = [dict(bg, turn="bg", index=k) for k in range(4)]
                rows.append(dict(turn="append", send_ns=t[32], first_ns=t[33], prompt_tokens=11264, ok=True))
                (folder / "requests.jsonl").write_text(
                    "".join(json.dumps(dict(r, seed=case["seed"], mode=mode)) + "\n" for r in rows)
                )
                case["arms"][slot] = dict(
                    index=i,
                    timing=dict(
                        bg_tpot_mean_ms=sum(gaps) / 127,
                        bg_pre16_ms=1,
                        bg_event16_ms=(15 + peak) / 16,
                        bg_peak_contribution_ms=peak / 127,
                    ),
                )
            report = review(root, [case])
            self.assertAlmostEqual(report["cells"][0]["delta_tpot_ms"], -10 / 127)
            self.assertEqual(report["cells"][0]["interval_delta_ms"]["peak"], -10)
            self.assertEqual(report["cells"][0]["interval_delta_ms"]["next32"], 0)
            self.assertNotIn("chunks", json.dumps(report))
            case["arms"]["pcp2"]["timing"]["bg_pre16_ms"] += 1
            with self.assertRaisesRegex(ValueError, "bg_pre16_ms"):
                review(root, [case])
