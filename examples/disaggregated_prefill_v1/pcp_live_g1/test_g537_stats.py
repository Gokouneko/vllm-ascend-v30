# SPDX-License-Identifier: Apache-2.0
"""Offline repeated-append timing conservation, exclusions, and paired retrieval checks."""

import json
import unittest
from copy import deepcopy
from itertools import accumulate

from g537_plan import APPEND_OUTPUT, BG_INPUT, BG_OUTPUT, milestones
from g537_stats import measure, summarize

MS = 1_000_000


def _stream(turn, index, send, times):
    return dict(
        turn=turn,
        index=index,
        ok=True,
        prompt_tokens=BG_INPUT if turn == "bg" else 12288,
        n_tokens=len(times),
        send_ns=send,
        first_ns=times[0],
        last_ns=times[-1],
        done_ns=times[-1] + 1,
        chunks=[[t, 1] for t in times],
    )


def _events(k=8, load=4):
    marks = milestones(k)
    gaps = [MS] * (BG_OUTPUT - 1)
    for i, m in enumerate(marks):
        gaps[m - 1] = (i + 2) * MS
    times = list(accumulate(gaps, initial=2 * MS))
    bg = [_stream("bg", i, MS, times) for i in range(load)]
    appends = []
    for i, m in enumerate(marks):
        start = times[m - 1] + 1 + int(bool(i)) * MS
        # TTFT only overlaps the first millisecond of the event gap.
        appends.append(_stream("append", i, start, [start + (j + 1) * MS for j in range(APPEND_OUTPUT)]))
    return bg, appends


def _rows(load=4, k=2):
    rows = []
    base = measure(*_events(k, load))
    for seed in (1, 2):
        for owner in (4, 7):
            for slot in ("native1", "pcp1", "pcp2", "native2"):
                timing = dict(base, mixed_ms=42, warm_ms=0)
                # Four observations per seed. One slower observation and three faster ones.
                if slot.startswith("pcp"):
                    timing["warm_ms"] = 10
                    change = 0.5 if owner == 4 and slot == "pcp2" else -0.25
                    if seed == 2:
                        change = 0.125
                    timing["tpot_ms"] += change
                    timing["other_share_ms"] += change
                rows.append(
                    dict(
                        index=len(rows),
                        slot=slot,
                        owner=owner,
                        seed=seed,
                        background=load,
                        injections=k,
                        timing=timing,
                        append_inputs=[f"q{seed}-{i}" for i in range(k)],
                        append_outputs=["x"] * k,
                        append_correct=[True] * k,
                        background_inputs=[f"bg{i}" for i in range(load)],
                        background_outputs=["y"] * load,
                    )
                )
    return rows


class TestRepeatedTiming(unittest.TestCase):
    def test_decomposition(self):
        for k in (1, 2, 4, 8):
            for load in (4, 16):
                with self.subTest(k=k, load=load):
                    bg, appends = _events(k, load)
                    # One background observer saw the first event one millisecond later.
                    for entry in bg[0]["chunks"][32:]:
                        entry[0] += MS
                    bg[0]["last_ns"] += MS
                    bg[0]["done_ns"] += MS
                    value = measure(bg, appends)
                    total = sum(i + 2 for i in range(k)) + 1 / load
                    self.assertAlmostEqual(value["pre16_ms"], 1)
                    self.assertAlmostEqual(value["ttft_ms"], 1)
                    self.assertAlmostEqual(value["peak_ms"], total / k)
                    self.assertAlmostEqual(value["tpot_ms"], (255 - k + total) / 255)
                    self.assertAlmostEqual(value["peak_share_ms"], total / 255)
                    self.assertAlmostEqual(value["other_share_ms"], (255 - k) / 255)
                    for i, e in enumerate(value["events"]):
                        self.assertAlmostEqual(e["peak_ms"], 2 + i + (0 if i else 1 / load))
                        self.assertEqual(e["target"], milestones(k)[i])
                        self.assertEqual(e["min_before"], milestones(k)[i])
                        self.assertEqual(e["max_before"], milestones(k)[i])

    def test_invalid_windows_and_bad_streams(self):
        bg, appends = _events()
        for bad in (
            dict(send_ns=bg[0]["chunks"][31][0]),
            dict(index=1),
            dict(prompt_tokens=8192),
            dict(done_ns=appends[1]["send_ns"] + 1),
            dict(n_tokens=19),
            dict(first_ns=appends[0]["send_ns"]),
            dict(ok=False),
        ):
            with self.subTest(field=next(iter(bad))), self.assertRaises(ValueError):
                measure(bg, [dict(appends[0], **bad), *appends[1:]])
        with self.assertRaisesRegex(ValueError, "injection window"):
            measure(bg, [dict(appends[1], index=0), *appends[1:]])
        with self.assertRaisesRegex(ValueError, "background coverage"):
            measure(bg, [*appends[:7], _stream("append", 7, bg[0]["last_ns"] - 1, [bg[0]["last_ns"]] * 20)])
        bg[1]["chunks"][12][0] = 0
        with self.assertRaisesRegex(ValueError, "timestamps"):
            measure(bg, appends)

    def test_half_open_and_no_double_count(self):
        bg, _ = _events(1)
        t = [pair[0] for pair in bg[0]["chunks"]]
        # The 2 ms gap ends exactly when we send, so it is outside TTFT.
        append = _stream("append", 0, t[32], [t[33] + j for j in range(20)])
        value = measure(bg, [append])
        self.assertEqual(value["peak_ms"], 1)
        self.assertEqual(value["pre16_ms"], 17 / 16)
        # Even disjoint TTFTs cannot both own a single long gap that spans both sends.
        bg, e = _events(2)
        e[0] = _stream("append", 0, e[0]["send_ns"], [e[1]["send_ns"] - 20 + j for j in range(20)])
        with self.assertRaisesRegex(ValueError, "same peak"):
            measure(bg, e)

    def test_merged_sse_keeps_endpoint_tpot(self):
        bg, appends = _events()
        base = measure(bg, appends)
        for row in (appends[0], bg[-1]):
            row["chunks"][1:3] = [[row["chunks"][2][0], 2]]
        value = measure(bg, appends)
        self.assertEqual(value["tpot_ms"], base["tpot_ms"])
        self.assertEqual(value["ttft_ms"], base["ttft_ms"])
        self.assertEqual(value["merged_bg_chunks"], 1)
        self.assertEqual(value["events"][0]["merged_chunks"], 1)
        self.assertTrue(all(value[key] is None for key in ("peak_ms", "peak_share_ms", "other_share_ms", "pre16_ms")))


class TestPairedFrequency(unittest.TestCase):
    def test_matched_change_from_one_injection(self):
        once = _rows(4, 1)
        repeated = _rows(4, 8)
        for row in repeated:
            if row["slot"].startswith("pcp"):
                row["timing"]["tpot_ms"] += 0.25
                row["timing"]["other_share_ms"] += 0.25
            if row["seed"] == 2:
                row["append_inputs"][0] = "other first prompt"
        result = summarize(once + repeated)["by_background"]["4"]["8"]["tpot_vs_once"]
        self.assertEqual((result["matched_seeds"], result["excluded_seeds"]), ([1], [2]))
        self.assertAlmostEqual(result["delta_change_ms"], 0.25)
        self.assertEqual(result["improved_seeds"], 0)
        for row in once:
            row["background_inputs"][0] = "different background"
        result = summarize(once + repeated)["by_background"]["4"]["8"]["tpot_vs_once"]
        self.assertIsNone(result["delta_change_ms"])
        self.assertFalse(result["matched_seeds"])

    def test_weighting_by_seed_and_quality(self):
        rows = _rows()
        rows[1]["append_outputs"][0] = "different"
        rows[1]["append_correct"][0] = False
        rows[1]["background_outputs"][0] = "different"
        rows[0]["append_correct"] = [True, False]
        rows += [dict(rows[0], warmup=True), dict(rows[1], slot="audit")]
        rows += _rows(16, 4)
        rows.reverse()
        data = summarize(rows)
        json.dumps(data, allow_nan=False)
        self.assertEqual(set(data["by_background"]["16"]), {"4"})
        cell = data["by_background"]["4"]["2"]
        self.assertEqual(cell["matched_seeds"], [1, 2])
        self.assertEqual(set(cell["by_owner"]), {"4", "7"})
        tpot = cell["timing"]["tpot_ms"]
        self.assertEqual((tpot["n"], tpot["pairs"]), (2, 8))
        self.assertAlmostEqual(tpot["mean_ms"]["native"], 258 / 255)
        d = ((-0.25 * 3 + 0.5) / 4 + 0.125) / 2
        self.assertAlmostEqual(tpot["mean_ms"]["pcp"], 258 / 255 + d)
        self.assertAlmostEqual(tpot["delta_ms"]["mean"], d)
        self.assertAlmostEqual(tpot["change_pct"], 100 * d / (258 / 255))
        self.assertEqual(tpot["delta_ms"]["faster_seeds"], 1)
        self.assertEqual(tpot["delta_ms"]["faster_pairs"], 3)
        self.assertIsNone(cell["timing"]["warm_ms"]["change_pct"])
        score = cell["paired_scores"]
        self.assertEqual(
            score["append"], dict(n=16, excluded=0, lost=1, gained=1, both_correct=14, both_wrong=0, changed=1)
        )
        self.assertEqual(score["background"], dict(n=32, excluded=0, changed=1))

    def test_mismatches_and_per_metric_missing_seeds(self):
        rows = _rows()
        rows[1]["append_inputs"][0] = "other"
        rows[2]["background_inputs"][1] = "other"
        for key in ("peak_ms", "peak_share_ms", "other_share_ms", "pre16_ms"):
            rows[9]["timing"][key] = None
        cell = summarize(rows)["by_background"]["4"]["2"]
        self.assertEqual(cell["matched_seeds"], [2])
        self.assertEqual(cell["excluded_seeds"], {"1": ["append_inputs", "background_inputs"]})
        self.assertEqual(cell["paired_scores"]["matched_pairs"], 6)
        self.assertEqual(cell["paired_scores"]["append"]["excluded"], 4)
        self.assertEqual(cell["paired_scores"]["background"]["excluded"], 8)
        self.assertEqual(cell["timing"]["tpot_ms"]["n"], 1)
        self.assertEqual(cell["timing"]["peak_ms"]["missing_seeds"], [2])
        self.assertIsNone(cell["timing"]["peak_ms"]["mean_ms"]["pcp"])
        self.assertEqual(cell["timing"]["partition_tpot_ms"]["n"], 0)
        self.assertEqual(cell["by_owner"]["7"]["timing"]["peak_ms"]["n"], 2)
        json.dumps(cell, allow_nan=False)

    def test_reuse_only_scores_identical_unleaked_inputs(self):
        rows = _rows()
        for row in rows:
            row.update(reuse_input="same", reuse_leaked=False, reuse_correct=True, reuse_output="code")
        rows[0]["reuse_leaked"] = True
        rows[2]["reuse_input"] = "other"
        rows[5].update(reuse_correct=False, reuse_output="wrong")
        cell = summarize(rows)["by_background"]["4"]["2"]
        self.assertEqual(cell["paired_scores"]["append"]["n"], 16)
        self.assertEqual(
            cell["paired_scores"]["reuse"],
            dict(n=6, excluded=2, lost=1, gained=0, both_correct=5, both_wrong=0, changed=1),
        )
        del rows[-1]["reuse_input"]
        with self.assertRaisesRegex(ValueError, "reuse"):
            summarize(rows)

    def test_partition_means_exclude_merged_streams_together(self):
        rows = _rows()
        rows[0]["timing"].update(peak_ms=None, peak_share_ms=None, other_share_ms=None, pre16_ms=None)
        t = summarize(rows)["by_background"]["4"]["2"]["timing"]
        self.assertEqual((t["tpot_ms"]["n"], t["partition_tpot_ms"]["n"]), (2, 1))
        self.assertAlmostEqual(
            t["partition_tpot_ms"]["delta_ms"]["mean"],
            t["peak_share_ms"]["delta_ms"]["mean"] + t["other_share_ms"]["delta_ms"]["mean"],
        )
        rows[-1]["timing"]["other_share_ms"] += 0.125
        with self.assertRaisesRegex(ValueError, "decomposition"):
            summarize(rows)

    def test_missing_slot_or_invalid_records(self):
        rows = _rows()
        for bad in (rows[1:], [*rows, rows[1]], rows[4:], []):
            with self.assertRaises(ValueError):
                summarize(bad)
        for field, value in (("append_correct", [1, False]), ("append_inputs", ["x"]), ("background_outputs", [])):
            bad = deepcopy(rows)
            bad[0][field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                summarize(bad)
        rows[0]["timing"]["tpot_ms"] = float("nan")
        with self.assertRaisesRegex(ValueError, "tpot_ms"):
            summarize(rows)
