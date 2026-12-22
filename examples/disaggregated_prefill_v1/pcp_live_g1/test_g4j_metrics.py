# SPDX-License-Identifier: Apache-2.0
"""Synthetic G4J service records with a single append window and one or two background stalls."""

import json
import unittest

import g4j_plan
from g4j_metrics import summarize
from test_g2_metrics import stream


def _row(turn, times, i=0):
    row = stream(turn, times, i)
    return dict(row, prompt_ids=[900001, i], output_ids=[900002] * len(times), request_id=f"private-{turn}-{i}")


def _records(chunks):
    spec = dict(g3=True, g4j=True, chunks=chunks, pairs=8, backgrounds=g4j_plan.backgrounds(chunks), lengths=[4096])
    records = []
    for t in g4j_plan.trials(spec):
        costs = [38] if chunks == 1 else [28, 29]
        if t["mode"] == "C":
            costs = [28] if chunks == 1 else [22, 23]
        if not t["pair"]:
            costs = [100] * chunks
        n = t["background"]
        first = 107 + sum(costs)
        # 32 arrivals before the append. Gaps at output 33 and 34 are both in the same TTFT window.
        times = [20 + 2 * i + 18 * (i >= 32) + sum(costs[: max(0, i - 32)]) for i in range(96)]
        turns = dict(
            prime=_row("prime", [6, 7]),
            bg=[_row("bg", times, i) for i in range(n)],
            append=_row("append", [first, first + 1]),
            reuse=_row("reuse", [600, 601]),
        )
        steps = [dict(mixed_ms=v, positions=[33 + i] * n, debug="private-step") for i, v in enumerate(costs)]
        records.append(dict(trial=t, turns=turns, steps=steps))
    return records


class TestG4JMetrics(unittest.TestCase):
    def test_peak_sum_and_complete_stream_tpot_have_distinct_denominators(self):
        records = dict(single=_records(1), chunked=_records(2))
        records["chunked"].reverse()
        result = summarize(records)
        self.assertFalse(result["review"])
        self.assertEqual([len(c["samples"]) for c in result["cells"]], [18, 18, 18])
        comparisons = result["comparisons"]
        self.assertEqual(len(comparisons), 5)
        single = comparisons["single_8_B1_vs_C"]["all"]
        self.assertEqual(single["orders"], {"B1": 4, "C": 4})
        self.assertEqual(single["metrics"]["bg_append_max_gap_ms"]["mean_ms"], -10)
        within = comparisons["chunked_16_B1_vs_C"]
        self.assertEqual(within["matched"]["pairs"], 8)
        self.assertEqual(within["all"]["inputs"], {"1": 4, "2": 4})
        stats = within["all"]["metrics"]
        self.assertEqual(stats["d_mixed_total_ms"]["mean_ms"], -12)
        self.assertEqual(stats["d_mixed_max_ms"]["mean_ms"], -6)
        self.assertEqual(stats["bg_append_max_gap_ms"]["mean_ms"], -6)
        self.assertEqual(stats["append_ttft_ms"]["mean_ms"], -12)
        self.assertAlmostEqual(stats["bg_tpot_mean_ms"]["mean_ms"], -12 / 95)
        cross = comparisons["C_16_single_vs_chunked"]
        self.assertTrue(cross["observational"])
        self.assertIsNone(cross["matched"])
        self.assertEqual(cross["first_step_matched"]["pairs"], 8)
        stats = cross["all"]["metrics"]
        self.assertEqual(stats["d_mixed_max_ms"]["mean_ms"], -5)
        self.assertEqual(stats["append_ttft_ms"]["mean_ms"], 17)
        self.assertEqual(stats["bg_tpot_mean_ms"]["lower"], 0)
        self.assertAlmostEqual(stats["bg_tpot_mean_ms"]["mean_ms"], 17 / 95)
        self.assertEqual(comparisons["B1_16_single_vs_chunked"]["all"]["metrics"]["append_ttft_ms"]["mean_ms"], 19)

    def test_second_step_shift_and_early_or_late_branches_preserve_all_assignments(self):
        records = _records(2)
        edited = next(r for r in records if r["trial"]["pair"] == 1 and r["trial"]["mode"] == "C")
        edited["steps"][1]["positions"][2] = 35
        for i, first in enumerate((7, 33, 34, 88)):
            edited["turns"]["bg"][i]["output_ids"][first] = 900003
        edited["turns"]["append"]["output_ids"][0] = 900004
        edited["turns"]["reuse"]["prompt_ids"][1] = 900004
        result = summarize(dict(chunked=records))
        self.assertTrue(result["review"])
        self.assertEqual(len(result["comparisons"]), 1)
        within = result["comparisons"]["chunked_16_B1_vs_C"]
        self.assertEqual((within["all"]["pairs"], within["matched"]["pairs"]), (8, 7))
        self.assertEqual((within["background_changes"], within["target_changes"]), (4, 2))
        self.assertEqual((within["target_input_changes"], within["target_output_changes"]), (1, 1))
        row = within["rows"][0]
        self.assertEqual(row["shifted_by_step"], [[], [2]])
        self.assertCountEqual(row["excluded"], ["background_changed", "target_changed", "different_position"])
        self.assertEqual(
            row["target_changes"],
            [dict(turn="append", field="output", first=0), dict(turn="reuse", field="input", first=1)],
        )
        self.assertEqual(row["background_changes"][0]["before_send"], [True, True])
        self.assertEqual(row["background_changes"][2]["vs_steps"], [["after", "at"], ["after", "before"]])
        serialized = json.dumps(result, allow_nan=False)
        for text in ("900001", "900002", "900003", "900004", "private-", "sha256", "request_id", "output_ids"):
            self.assertNotIn(text, serialized)

    def test_merged_chunks_do_not_hide_missing_gaps(self):
        records = _records(1)
        edited = next(r for r in records if r["trial"]["pair"] == 2 and r["trial"]["background"] == 8)
        bg = edited["turns"]["bg"][0]
        bg["chunks"][32:34] = [[bg["chunks"][33][0], 2]]
        result = summarize(dict(single=records))
        self.assertTrue(result["review"])
        comparison = result["comparisons"]["single_8_B1_vs_C"]
        self.assertEqual(comparison["all"]["metrics"]["bg_tpot_mean_ms"]["valid"], 8)
        gap = comparison["all"]["metrics"]["bg_append_max_gap_ms"]
        self.assertEqual(gap["valid"], 7)
        self.assertIsNone(gap["mean_ms"])
        self.assertEqual(comparison["matched"]["pairs"], 7)
        self.assertEqual(comparison["rows"][1]["excluded"], ["missing_timing"])

    def test_reject_wrong_schedule_nonfinite_times_and_malformed_steps(self):
        records = _records(2)
        for edit in (
            dict(trial=dict(records[0]["trial"], g4c_stream=2)),
            dict(steps=records[0]["steps"][:1]),
            dict(steps=[records[0]["steps"][0]] * 2),
            dict(steps=[dict(records[0]["steps"][0], mixed_ms=float("nan")), records[0]["steps"][1]]),
        ):
            with self.assertRaises(ValueError):
                summarize(dict(chunked=[dict(records[0], **edit), *records[1:]]))
        with self.assertRaises(ValueError):
            summarize(dict(chunked=records[1:]))
