# SPDX-License-Identifier: Apache-2.0
"""Check independent per-stream window boundaries and all-or-nothing availability."""

import unittest

from g516_window import window_metrics
from test_g2_metrics import stream


class TestWindowMetrics(unittest.TestCase):
    def test_per_stream_alignment_full_straddling_gap_and_equal_weights(self):
        # Send at 100. The first stream has 16 x 2 ms before 99 and 17 + 15 x 1 ms after.
        left = stream("bg", [*range(67, 100, 2), *range(116, 132), 300])
        # The second stream has extra leading gaps and a boundary exactly at send.
        # The 16th event gap ends exactly at the first append token (116).
        right = stream("bg", [5, 10, *range(36, 100, 4), *range(100, 117)], 1)
        result = window_metrics(dict(append=stream("append", [116, 120]), bg=[left, right]))
        self.assertEqual(result, dict(bg_pre16_ms=3.0, bg_event16_ms=1.5, bg_event16_excess_ms=-1.5))

    def test_no_partial_or_cross_stream_windows(self):
        append = stream("append", [116, 120])
        valid = stream("bg", list(range(80, 131)))
        other = list(range(84, 117))
        for rows, target in (
            ([], append),
            ([valid, stream("bg", other[1:], 1)], append),
            ([valid, stream("bg", other[:-1], 1)], append),
            ([valid, stream("bg", list(range(101, 150)), 1)], append),
            ([valid, stream("bg", list(range(40, 101)), 1)], append),
            ([valid], stream("append", [117, 120])),
            ([valid], stream("append", [116, 120], counts=[2, 1])),
            ([valid, stream("bg", other, 1, counts=[1] * 32 + [2])], append),
        ):
            with self.subTest(rows=rows, target=target):
                result = window_metrics(dict(append=target, bg=rows))
                self.assertEqual(result, dict(bg_pre16_ms=None, bg_event16_ms=None, bg_event16_excess_ms=None))
