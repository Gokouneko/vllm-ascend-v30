# SPDX-License-Identifier: Apache-2.0
"""CPU-only checks of the G5.36 four-arm comparison."""

import json
import unittest
from copy import deepcopy

from g534_stats import PRE, TPOT
from g536_stats import INTERACTION, summarize
from test_g534_stats import _grid


def _reports(smoke=False):
    cases = _grid()
    eager = dict(
        devices=[4, 5, 6, 7], smoke=smoke, checkpoint=dict(config_sha256="a" * 64), cases=cases[:1] if smoke else cases
    )
    return eager, deepcopy(eager)


def _change_history(case):
    for name, arm in case["arms"].items():
        if name != "audit":
            arm["append_prompt_sha256"] = "b" * 64


class TestG536Stats(unittest.TestCase):
    def test_graph_output_changes_and_reuse_exclusions_are_separate(self):
        eager, graph = _reports(smoke=True)
        row = graph["cases"][0]
        row["vs_eager"] = {
            slot: dict(
                same_inputs=dict(append=True, reuse=True),
                eligible=dict(append=True, reuse=True),
                first_changes=[],
            )
            for slot in ("native1", "native2", "pcp1", "pcp2", "warm1", "warm2")
        }
        pair = row["vs_eager"]["pcp1"]
        pair["first_changes"] = [dict(turn="append", position=20)]
        pair["same_inputs"]["reuse"] = pair["eligible"]["reuse"] = False
        row["arms"]["pcp1"]["correct"]["append"] = False
        block = summarize(eager, graph)["by_background"]["4"]
        score = block["paired_scores"]["D-B"]
        self.assertEqual((score["append"]["changed"], score["append"]["lost"]), (1, 1))
        self.assertEqual((score["reuse"]["n"], score["reuse"]["excluded"]), (1, 1))
        self.assertEqual(block["timing"][TPOT]["n"], 1)
        pair["same_inputs"]["append"] = pair["eligible"]["append"] = False
        block = summarize(eager, graph)["by_background"]["4"]
        self.assertEqual(block["timing"][TPOT]["n"], 0)

    def test_interaction_averages_owners_and_repeats_before_seed_contrasts(self):
        eager, graph = _reports()
        for case in graph["cases"]:
            for i in (1, 2):
                case["arms"][f"native{i}"]["timing"][TPOT] -= 3
                case["arms"][f"pcp{i}"]["timing"][TPOT] -= 5 if case["owner"] == 4 else 3
            if case["seed"] == 100:
                case["arms"]["pcp1"]["timing"][TPOT] += 24
        graph["cases"].reverse()
        block = summarize(eager, graph)["by_background"]["4"]
        result = block["timing"][TPOT]
        self.assertEqual(result["n"], 6)
        self.assertEqual(result["mean_ms"], dict(A=10, B=8, C=7, D=6))
        self.assertEqual(
            {k: v["mean"] for k, v in result["delta_ms"].items()},
            {"B-A": -2, "D-C": -1, "C-A": -3, "D-B": -2, INTERACTION: 1},
        )
        self.assertEqual(result["delta_ms"][INTERACTION], dict(mean=1, median=-1, faster=5, slower=1))
        self.assertEqual(block["by_owner"]["4"]["timing"][TPOT]["delta_ms"][INTERACTION]["median"], -2)
        self.assertEqual(block["by_owner"]["7"]["timing"][TPOT]["delta_ms"][INTERACTION]["median"], 0)
        self.assertEqual(block["timing"]["warm_plus_ttft_ms"]["mean_ms"], dict(A=41, B=32, C=41, D=32))

    def test_exclude_one_seed_globally_but_keep_other_owner_and_quality(self):
        eager, graph = _reports()
        _change_history(graph["cases"][0])
        for report in (eager, graph):
            _change_history(report["cases"][1])
        graph["cases"][2]["comparisons"]["native1_vs_pcp1"]["eligible"]["append"] = False
        graph["cases"][3]["arms"]["pcp1"]["timing"][PRE] = None
        graph["cases"][0]["arms"]["pcp2"]["correct"]["append"] = False
        graph["cases"][0]["arms"]["pcp1"]["reuse_leaked"] = True
        graph["cases"][0]["comparisons"]["native2_vs_pcp2"]["same_inputs"]["reuse"] = False
        loads = summarize(eager, graph)["by_background"]
        block = loads["4"]
        self.assertEqual(block["matched_seeds"], [103, 104, 105])
        self.assertIn("cross_deployment_append_changed", block["excluded_seeds"]["100"])
        self.assertIn("cross_owner_append_changed", block["excluded_seeds"]["101"])
        self.assertIn("graph_append_ineligible_or_changed", block["excluded_seeds"]["102"])
        self.assertEqual(block["timing"][PRE]["missing_seeds"], [103])
        self.assertEqual(block["timing"][PRE]["n"], 2)
        self.assertEqual(block["timing"][TPOT]["n"], 3)
        self.assertEqual(block["by_owner"]["7"]["timing"][PRE]["n"], 6)
        self.assertEqual(loads["16"]["timing"][PRE]["n"], 6)
        graph_scores = block["paired_scores"]["D-C"]
        self.assertEqual(graph_scores["append"]["n"], 23)
        self.assertEqual(graph_scores["append"]["lost"], 1)
        self.assertEqual(graph_scores["reuse"]["excluded"], 2)
        self.assertEqual(block["paired_scores"]["B-A"]["reuse"]["n"], 24)

    def test_no_comparable_smoke_input_and_invalid_design(self):
        eager, graph = _reports(smoke=True)
        _change_history(graph["cases"][0])
        block = summarize(eager, graph)["by_background"]["4"]
        self.assertEqual(block["timing"][TPOT]["n"], 0)
        self.assertIsNone(block["timing"][TPOT]["delta_ms"][INTERACTION]["mean"])
        json.dumps(block, allow_nan=False)
        for override in (dict(checkpoint={}), dict(smoke=False), dict(devices=[0, 1, 2, 3]), dict(cases=[])):
            with self.subTest(override=override), self.assertRaises(ValueError):
                summarize(eager, dict(graph, **override))
        graph["cases"][0]["owner"] = 7
        with self.assertRaisesRegex(ValueError, "decoder, load or seed"):
            summarize(eager, graph)


if __name__ == "__main__":
    unittest.main()
