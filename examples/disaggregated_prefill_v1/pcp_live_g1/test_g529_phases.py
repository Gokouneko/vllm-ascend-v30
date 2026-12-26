# SPDX-License-Identifier: Apache-2.0
"""Check TTFT conservation and per-stream TPOT boundaries on CPU."""

import unittest

import g529_phases as phases
import review_g528

MS = 1_000_000


def _stream(times):
    return dict(
        ok=True,
        send_ns=0,
        first_ns=times[0] * MS,
        last_ns=times[-1] * MS,
        done_ns=times[-1] * MS,
        n_tokens=len(times),
        chunks=[[t * MS, 1] for t in times],
    )


def _case(count=2, width=4):
    append = _stream([370, 380])
    append["send_ns"] = 315 * MS
    starts = [32 + i % 2 for i in range(16)]
    streams = []
    for i, p in enumerate(starts):
        # Exercise the first and last interval of the post window and both adjacent boundaries.
        extra = {1: 4, p: 40, p + count: 3, p + count + 15: 2, p + count + 16: 8}
        if count == 2:
            extra[p + 1] = 30
        times = [0]
        for j in range(1, 128):
            times.append(times[-1] + 10 + extra.get(j, 0))
        streams.append(dict(_stream(times), prompt_tokens=10, output_ids=[i] * 128))
    turns = dict(append=append, bg=streams)
    workers = []
    for j, (entry, start, ready) in enumerate(((316, 318, 336), (340, 341, 360))[:count]):
        order = list(range(16))[:: -1 if j else 1]
        worker = dict(
            width=width,
            decode_lengths=[10 + starts[i] + j for i in order],
            decode_ids=order,
            top1=order,
            mixed_ms=15,
            exchange_ms=0 if width == 1 else 6,
            g516=dict(worker_entry_ns=entry * MS, mixed_start_ns=start * MS, logits_ready_ns=ready * MS),
        )
        if width > 1:
            worker["g515"] = dict(ids_exchange_ms=1, kv_exchange_ms=4, hidden_exchange_ms=1)
        workers.append(worker)
    cost = 40 if count == 1 else 70
    timing = dict(
        bg_pre16_ms=10,
        mixed_gap_excess_ms=cost,
        append_ttft_ms=55,
        mixed_ms=15 * count,
        exchange_ms=0 if width == 1 else 6 * count,
        kv_exchange_ms=0 if width == 1 else 4 * count,
        full_adjusted_tpot_ms=(4 + cost + 5 + 8) / 127,
    )
    arm = dict(timing=timing, width=width, aligned_streams=16)
    return turns, workers, arm, review_g528._gap(turns, workers, arm)


class TestG529Phases(unittest.TestCase):
    def test_single_and_two_step_with_reordered_slots(self):
        for n, expected, mixed in ((1, (1, 2, 3, 0, 34, 1, 4, 1, 9), 40), (2, (1, 3, 7, 4, 10, 2, 8, 2, 18), 70)):
            with self.subTest(steps=n):
                result = phases.measure(*_case(n))
                self.assertEqual(tuple(result), phases.TTFT + phases.TPOT)
                self.assertEqual(tuple(result[k] for k in phases.TTFT), expected)
                for key, value in zip(phases.TPOT, (4, mixed, 5, 8)):
                    self.assertAlmostEqual(result[key], value / 127)

    def test_native_receipts(self):
        for n in (1, 2):
            result = phases.measure(*_case(n, width=1))
            self.assertEqual(sum(result[k] for k in phases.TTFT), 55)
            self.assertEqual(result["mixed_other_ms"], 15 * n)
            self.assertTrue(all(result[k] == 0 for k in phases.CLOCKS))

    def test_missing_and_ambiguous_gaps_only_disable_tpot(self):
        turns, workers, arm, gap = _case()
        for uncertain in (None, dict(gap, after=15)):
            result = phases.measure(turns, workers, arm, uncertain)
            self.assertEqual(sum(result[k] for k in phases.TTFT), 55)
            self.assertTrue(all(result[k] is None for k in phases.TPOT))
        turns["bg"][0]["chunks"][:2] = [[0, 2]]
        result = phases.measure(turns, workers, arm, gap)
        self.assertTrue(all(result[k] is None for k in phases.TPOT))

    def test_clock_or_delivery_conflict(self):
        for item in ("entry", "logits", "first"):
            with self.subTest(item=item), self.assertRaises(ValueError):
                turns, workers, arm, gap = _case()
                if item == "entry":
                    workers[1]["g516"]["worker_entry_ns"] = 335 * MS
                elif item == "logits":
                    workers[1]["g516"]["logits_ready_ns"] = 371 * MS
                else:
                    turns["append"]["first_ns"] += MS
                phases.measure(turns, workers, arm, gap)

    def test_stale_totals_and_bad_exchange(self):
        for item in ("append_ttft_ms", "full_adjusted_tpot_ms", "low_ms", "hidden_exchange_ms"):
            with self.subTest(item=item), self.assertRaises(ValueError):
                turns, workers, arm, gap = _case()
                table = (
                    gap if item == "low_ms" else workers[0]["g515"] if item == "hidden_exchange_ms" else arm["timing"]
                )
                table[item] += 1
                phases.measure(turns, workers, arm, gap)
