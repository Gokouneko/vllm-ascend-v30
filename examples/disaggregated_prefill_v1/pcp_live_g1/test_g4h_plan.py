# SPDX-License-Identifier: Apache-2.0
"""Check G4H counterbalancing, on-demand exchanges and held-out input identity."""

from __future__ import annotations

import argparse
import unittest
from collections import Counter, defaultdict
from itertools import combinations, permutations

import launch_g3
from g2_client import input_rngs
from g3_plan import suite_trials
from g4h_plan import ARMS, SHAPES


def _plan():
    parser = argparse.ArgumentParser()
    launch_g3._args(parser, experiment="G4H")
    return launch_g3._plan(parser.parse_args([], namespace=argparse.Namespace(model="/m", link_port=29587)))


class TestG4HPlan(unittest.TestCase):
    def test_interleaved_williams_design_and_on_demand_admission(self):
        plan = _plan()
        sequence = suite_trials(plan)
        self.assertEqual(len(sequence), 204)
        self.assertEqual((sequence[0]["g4f_arm"], sequence[0]["suffix"]), ("E", 4096))
        expected = {"B1": ("B1", "B1"), "R": ("B1", "B1"), "A": ("AUTO", "AUTO"), "E": ("AUTO", "E")}
        strata = defaultdict(list)
        cells = defaultdict(list)
        for i in range(0, len(sequence), 4):
            block = sequence[i : i + 4]
            cell, pair, stream = (block[0][k] for k in ("cell", "pair", "g4c_stream"))
            self.assertEqual(stream, 2 if pair and pair % 2 == 0 else 1)
            cells[pair].append(cell)
            order = [t["g4f_arm"] for t in block]
            self.assertCountEqual(order, ARMS)
            for index, t in enumerate(block, i):
                self.assertEqual((t["index"], t["cell"], t["pair"], t["g4c_stream"]), (index, cell, pair, stream))
                self.assertEqual((t["suffix"], t["background"]), SHAPES[cell])
                self.assertEqual((t["mode"], t["append_arm"]), expected[t["g4f_arm"]])
                self.assertEqual(t["phase"], "timing" if pair else "warmup")
                self.assertNotIn("decision", t)
            if pair:
                strata[cell, stream, pair > 8].append(order)
        self.assertEqual(list(cells), list(range(17)))
        for group in cells.values():
            self.assertCountEqual(group, range(3))
        self.assertEqual(len(strata), 12)
        for orders in strata.values():
            for slot in zip(*orders):
                self.assertCountEqual(slot, ARMS)
            self.assertCountEqual([edge for row in orders for edge in zip(row, row[1:])], permutations(ARMS, 2))
            counts = Counter(edge for row in orders for edge in combinations(row, 2))
            self.assertEqual(counts, {edge: 2 for edge in permutations(ARMS, 2)})

    def test_reject_stale_or_mixed_plans(self):
        plan = _plan()
        for fields in (dict(g4g=True), dict(accuracy_only=True), dict(pairs=24), dict(lengths=[4096])):
            with self.subTest(fields=fields), self.assertRaises(ValueError):
                suite_trials(dict(plan, **fields))
        plan["e_layouts"]["4096/8"]["H"]["down"][0][0] += 1
        with self.assertRaises(ValueError):
            suite_trials(plan)

    def test_fresh_background_and_target_share_only_the_prime_with_g4g(self):
        def draws(version, stream):
            rng = input_rngs(19884, stream, version)
            return {key: source.getrandbits(128) for key, source in rng.items()}

        runs = [draws(version, stream) for version in ("G4G", "G4H") for stream in (1, 2)]
        self.assertEqual(len({run["prime"] for run in runs}), 1)
        for key in ("bg", "append", "reuse"):
            self.assertEqual(len({run[key] for run in runs}), 4)
        self.assertEqual(draws("G4H", 1), runs[2])
        self.assertEqual(draws("G4C", 2), runs[1])
