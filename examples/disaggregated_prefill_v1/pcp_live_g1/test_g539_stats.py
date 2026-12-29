# SPDX-License-Identifier: Apache-2.0
"""Matched decoder schedule contrasts on CPU, including incomplete SSE evidence."""

import unittest
from itertools import product

from g539_stats import ADJUSTED, PEAK, PRE, TPOT, summarize, table
from test_g538_stats import _cases as length_cases


def _cases(counts=(4, 1, 2), *, smoke=True, eager=False):
    cells = []
    for mode, k in product(("graph", "eager") if eager else ("graph",), counts):
        for c in length_cases((8192,), smoke=smoke):
            c.update(mode=mode, chunks=k)
            for slot, arm in c["arms"].items():
                local, audit = slot.startswith("native"), slot == "audit"
                width, size = 1 if local else 4, 8192 // k
                checked = 96 if audit else 0
                tpot = ({1: 35, 2: 31, 4: 32} if local else {1: 30, 2: 27, 4: 31})[k]
                if mode == "eager":
                    tpot += 32 if k == 2 else 30
                arm.update(
                    width=width,
                    reuse_hit=16384,
                    prefix_audit=audit,
                    prefix_phase="native" if local else "prime",
                    checked_tensors=checked * k,
                    inputs_sha256=f"input-{c['seed']}",
                    reuse_prompt_sha256="reuse",
                    outputs_sha256=dict(append="a", reuse="r", bg=["b"] * c["background"]),
                    steps=[
                        dict(
                            index=j,
                            tokens=size,
                            shard=size // width,
                            prefix=8192 + j * size,
                            checked_tensors=checked,
                            mixed_ms=100 / k + 5,
                            exchange_ms=1,
                            mean_gap_ms=100 / k + 10,
                        )
                        for j in range(k)
                    ],
                    timing=dict(
                        bg_tpot_mean_ms=1000 if audit else tpot,
                        append_ttft_ms=120 + 5 * k,
                        prefix_budget_ms=140 + 5 * k,
                        warm_ms=20,
                        mixed_ms=100 + 5 * k,
                        exchange_ms=k,
                        bg_append_max_gap_ms=100 / k + 10,
                        bg_pre16_ms=28,
                        full_adjusted_tpot_ms=tpot - 28,
                        mixed_gap_excess_ms=100 - 18 * k,
                        mixed_tpot_excess_ms=(100 - 18 * k) / 127,
                    ),
                )
            cells.append(c)
    return cells


class TestChunkStats(unittest.TestCase):
    def test_four_streams_keeps_all_seeds_and_both_modes(self):
        cells = [c for c in _cases(smoke=False, eager=True) if c["background"] == 4 and c["owner"] == 7]
        report = summarize(cells, four_streams=True)
        self.assertEqual(report["status"], "G539_REVIEW")
        self.assertIn("four_streams_only", report["review_reasons"])
        self.assertEqual(set(report["by_background"]), {"4"})
        block = report["by_background"]["4"]
        self.assertEqual(block["matched_seeds"], list(range(39987, 39993)))
        self.assertEqual(block["by_owner"], {"7": block["by_mode"]})
        two = block["by_mode"]["graph"]["2"]
        self.assertEqual(two["vs_single_pcp"]["timing"][TPOT]["pairs"], 12)
        self.assertEqual(two["chunk_change_vs_eager_ms"], -2)
        cells[0]["arms"]["native2"]["inputs_sha256"] = "different"
        block = summarize(cells, four_streams=True)["by_background"]["4"]
        self.assertEqual(block["excluded_seeds"], [39987])
        for schedules in block["by_mode"].values():
            self.assertEqual(schedules["4"]["vs_single_pcp"]["timing"][TPOT]["pairs"], 10)

    def test_four_streams_rejects_wrong_profile_or_incomplete_grid(self):
        full = _cases(smoke=False)
        cells = [c for c in full if c["background"] == 4 and c["owner"] == 7]
        with self.assertRaises(ValueError):
            summarize(cells)
        with self.assertRaises(ValueError):
            summarize(_cases(), "G539_SMOKE", four_streams=True)
        for rows in (full, _cases(), cells[:-1], [c for c in full if c["background"] == 4]):
            with self.assertRaises(ValueError):
                summarize(rows, four_streams=True)
        cells[0]["order"] = "ABBA"
        with self.assertRaisesRegex(ValueError, "Unbalanced"):
            summarize(cells, four_streams=True)

    def test_paired_effects(self):
        cells = _cases(smoke=False, eager=True)
        cells.reverse()
        block = summarize(cells)["by_background"]["16"]
        two = block["by_mode"]["graph"]["2"]
        timing = two["vs_single_pcp"]["timing"]
        self.assertEqual(timing[TPOT]["mean_ms"], dict(baseline=30, pcp=27))
        self.assertEqual(timing[TPOT]["change_pct"], -10)
        self.assertEqual(timing[TPOT]["delta_ms"], dict(mean=-3, median=-3, faster_pairs=24, faster_seeds=6))
        self.assertEqual(timing[PEAK]["delta_ms"]["mean"], -50)
        self.assertEqual(timing["append_ttft_ms"]["delta_ms"]["mean"], 5)
        self.assertEqual(two["vs_native"]["timing"][TPOT]["delta_ms"]["mean"], -4)
        self.assertEqual(two["vs_single_native"]["timing"][TPOT]["delta_ms"]["mean"], -8)
        self.assertEqual(two["vs_eager_pcp"]["timing"][TPOT]["delta_ms"]["mean"], -32)
        self.assertEqual(two["chunk_change_vs_eager_ms"], -2)
        self.assertEqual(block["by_owner"]["4"]["graph"]["2"]["vs_native"]["timing"][TPOT]["pairs"], 12)

    def test_keep_balanced_owners_and_partial_windows(self):
        cells = _cases((1, 2), smoke=False)
        cells[0]["arms"]["pcp2"]["inputs_sha256"] = "different"
        cells[1]["arms"]["pcp1"]["timing"][PEAK] = None
        report = summarize(cells)
        block = report["by_background"]["4"]
        self.assertEqual(block["excluded_seeds"], [39987])
        for mode in (block["by_mode"], *block["by_owner"].values()):
            timing = mode["graph"]["2"]["vs_single_pcp"]["timing"]
            self.assertEqual(timing[TPOT]["n"], 5)
        peak = block["by_mode"]["graph"]["2"]["vs_single_pcp"]["timing"][PEAK]
        self.assertEqual((peak["n"], peak["missing_seeds"]), (4, [39988]))
        self.assertIn("-50.000*", table(report))
        self.assertFalse(report["by_background"]["16"]["excluded_seeds"])

    def test_endpoint_and_directly_matched_answers(self):
        cells = _cases((1, 2))
        a = cells[1]["arms"]["pcp1"]
        a["reuse_prompt_sha256"] = "changed"
        a["outputs_sha256"]["bg"][0] = "changed"
        a["outputs_sha256"]["append"] = "changed"
        a["correct"]["append"] = False
        cells[0]["arms"]["pcp2"]["reuse_leaked"] = True
        for field in (PRE, PEAK, ADJUSTED, "mixed_gap_excess_ms", "mixed_tpot_excess_ms"):
            a["timing"][field] = None
        report = summarize(cells, "G539_SMOKE")
        self.assertIn("n/a", table(report))
        block = report["by_background"]["4"]["by_mode"]["graph"]["2"]["vs_single_pcp"]
        self.assertEqual(block["timing"][TPOT]["pairs"], 2)
        self.assertEqual(block["timing"][PEAK]["missing_seeds"], [39987])
        scores = block["paired_scores"]
        self.assertEqual(scores["append"]["lost"], 1)
        self.assertEqual(scores["append"]["changed"], 1)
        self.assertEqual(scores["reuse"]["excluded"], 2)
        self.assertEqual(scores["background"], dict(n=8, changed=1, excluded=0))

    def test_unmatched(self):
        cells = _cases((1, 4))
        cells[0]["arms"]["pcp1"]["inputs_sha256"] = "different"
        other = summarize(cells, "G539_SMOKE")
        self.assertEqual(other["by_background"]["4"]["excluded_seeds"], [39987])
        self.assertEqual(table(other).count("no matched inputs"), 2)

    def test_reject_bad_schedules_and_timing(self):
        rows = _cases((2, 1), eager=True)
        for group in ([], rows[:-1], rows[:1], [*rows, rows[0]]):
            with self.assertRaises(ValueError):
                summarize(group, "G539_SMOKE")
        for slot, field, val in (
            ("audit", "checked_tensors", 96),
            ("pcp2", "steps", []),
            ("native1", "reuse_hit", 8192),
        ):
            with self.subTest(field=field), self.assertRaises(ValueError):
                cells = _cases((2, 1))
                cells[0]["arms"][slot][field] = val
                summarize(cells, "G539_SMOKE")
        rows[0]["arms"]["pcp2"]["timing"][TPOT] = float("nan")
        with self.assertRaisesRegex(ValueError, "metric"):
            summarize(rows, "G539_SMOKE")
