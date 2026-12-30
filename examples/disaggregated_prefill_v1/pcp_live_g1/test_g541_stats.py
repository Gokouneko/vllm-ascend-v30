# SPDX-License-Identifier: Apache-2.0
"""Synthetic full-batch worker windows for G5.41 load boundary checks."""

import csv
import json
import tempfile
import unittest
from pathlib import Path
from xml.etree import ElementTree

from g541_plan import trials
from g541_stats import summarize, table, write_outputs

PLATEAU = {1: 10, 4: 10, 8: 10, 12: 13, 16: 17, 20: 21, 23: 24, 24: 25}


def _windows(points, *, noise=None, smoke=False):
    jobs = trials(dict(loads=list(points), smoke=smoke))
    for job in jobs:
        n = job["load"]
        step = (noise or {}).get((n, job["seed"]), points[n])
        # Deliberately slow warmups would mask the measured knee if counted.
        ms = 500 if job["warmup"] else step
        job.update(
            times_ns=[1 + round(i * ms * 1e6) for i in range(65)],
            client_tpot_ms=ms + 0.1,
            client_p95_ms=ms + 0.7,
            ttft_ms=70,
        )
    return jobs


def _stats(points, *, noise=None, smoke=False):
    return summarize(_windows(points, noise=noise, smoke=smoke), loads=list(points), smoke=smoke)


class TestDecodeCurve(unittest.TestCase):
    def test_sustained_knee_and_latency_boundary(self):
        result = _stats(PLATEAU, noise={(12, 39987): 10})
        knee = result["knee"]
        self.assertEqual(knee["low_exit"], [8, 12])
        self.assertEqual(knee["high"], [8, 12])
        self.assertEqual(knee["confirmed_at"], 16)
        self.assertEqual(knee["agreeing_seeds"], list(range(39988, 39993)))
        point = result["curve"][3]
        self.assertEqual(point["worker_tpot_ms"], 13)
        self.assertAlmostEqual(point["tokens_s"], 12000 / 13)
        self.assertAlmostEqual(point["relative_gain"], (1.5 * 10 / 13 - 1) / 0.5)

    def test_no_knee_just_because_last_point_is_fastest(self):
        for points, low in (({1: 10, 4: 10, 8: 10}, None), ({1: 10, 4: 11, 8: 12, 16: 13, 24: 14}, [4, 8])):
            with self.subTest(points=points):
                result = _stats(points)
                self.assertEqual(result["knee"]["status"], "not_observed")
                self.assertEqual(result["knee"]["low_exit"], low)
                self.assertIsNone(result["knee"]["high"])

    def test_two_weak_intervals_need_the_same_five_seeds(self):
        points = {k: v for k, v in PLATEAU.items() if k <= 16}
        result = _stats(points, noise={(12, 39987): 10, (16, 39988): 13})
        self.assertEqual([p["weak_votes"] for p in result["curve"][-2:]], [5, 5])
        self.assertIsNone(result["knee"]["high"])
        # A later recovery prevents an early transient slowdown becoming a high-load rule.
        self.assertIsNone(_stats({**points, 20: 12})["knee"]["high"])

    def test_filter_small_load_gaps_and_flag_unconfirmed_edges(self):
        result = _stats({1: 10, 4: 10, 16: 10, 20: 11.8, 23: 11.9, 24: 12.5})
        self.assertEqual(result["curve"][-1]["gain_from_load"], 20)
        self.assertEqual(result["knee"]["status"], "not_observed")
        knee = _stats({1: 10, 4: 10, 8: 15})["knee"]
        self.assertEqual(knee["unconfirmed"], [4, 8])
        self.assertIsNone(knee["high"])
        self.assertEqual(knee["status"], "unconfirmed")

    def test_reject_invalid_or_duplicate_samples(self):
        points = {1: 10, 4: 10, 8: 15}
        jobs = _windows(points)
        for invalid in (
            jobs[:-1],
            [*jobs, jobs[-1]],
            [*jobs[:-1], dict(jobs[-1], times_ns=[1] * 65)],
            [*jobs[:-1], dict(jobs[-1], client_p95_ms=float("nan"))],
        ):
            with self.assertRaises(ValueError):
                summarize(invalid, loads=list(points), smoke=False)

    def test_irregular_step_clocks_merged_client_stream_and_smoke(self):
        jobs = _windows(PLATEAU, smoke=True)
        jobs[-1].update(
            times_ns=[1 + (i + 2 * max(i - 60, 0)) * 10**6 for i in range(65)],
            client_tpot_ms=None,
            client_p95_ms=None,
        )
        result = summarize(jobs, loads=[1, 4, 24], smoke=True)
        self.assertEqual(result["knee"]["status"], "smoke")
        self.assertIsNone(result["knee"]["low_exit"])
        self.assertIsNone(result["knee"]["high"])
        point = result["curve"][-1]
        self.assertEqual(point["worker_tpot_ms"], 72 / 64)
        self.assertEqual(point["worker_p95_ms"], 3)
        self.assertIsNone(point["client_tpot_ms"])
        self.assertEqual(point["client_p95_ms_seeds"], 0)
        self.assertIn("Smoke test", table(result))

    def test_archive_roundtrip_with_independent_chart_axes(self):
        stats = json.loads(json.dumps(_stats(PLATEAU), allow_nan=False))
        self.assertIn("(8, 12] confirmed at 16", table(stats))
        with tempfile.TemporaryDirectory() as tmp:
            path, chart = write_outputs(Path(tmp), stats, "graph")
            with path.open() as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual([int(r["load"]) for r in rows], list(PLATEAU))
            self.assertAlmostEqual(float(rows[-1]["tokens_s"]), 960)
            svg = ElementTree.parse(chart)
            self.assertEqual(len(svg.findall(".//{*}polyline")), 2)
            self.assertEqual(len(svg.findall(".//{*}circle")), 2 * len(PLATEAU))
            self.assertIn("GRAPH", chart.read_text())
