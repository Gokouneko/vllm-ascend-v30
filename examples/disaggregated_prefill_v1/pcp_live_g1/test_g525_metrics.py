# SPDX-License-Identifier: Apache-2.0
"""Check long-append service budgets and matched estimates independently of device timing."""

import sys
import unittest
from unittest.mock import patch

import launch_g5
from g5_plan import trials
from g525_verify import length_effect
from test_launch_g1 import SHADOW


class TestLongAppend(unittest.TestCase):
    def test_service_budgets(self):
        args = ["--dry-run", "--exp-dir", str(SHADOW), "--model", "/local/qwen", "--out", "/unused"]
        with patch.object(sys, "path", sys.path[:]):
            for flag, budget in (("--g524", 8192), ("--g525", 8320)):
                config = launch_g5.parse([flag, *args])
                services = launch_g5.services(config)
                self.assertEqual(config.budget, budget)
                for name in ("prefiller", "d4", "d5", "d6", "d7"):
                    cmd = services[name][0]
                    limit = int(cmd[cmd.index("--max-num-batched-tokens") + 1])
                    self.assertEqual(limit, 8192 if name == "prefiller" else budget)
                    self.assertGreaterEqual(
                        int(cmd[cmd.index("--max-model-len") + 1]), 8192 + max(config.lengths) + 160
                    )
                    if name != "prefiller":
                        self.assertGreaterEqual(limit, max(config.lengths) + config.background)
        spec = vars(config)
        self.assertEqual(spec["rules"], "4096:4,8192:4")
        for changed in (dict(budget=8192), dict(g524=True), dict(lengths=[8192]), dict(rules="2048:2,4096:4")):
            with self.subTest(changed=changed), self.assertRaises(ValueError):
                trials(dict(spec, **changed))

    @staticmethod
    def block(seed, length, effect):
        arms = {
            key: {"timing": {"bg_tpot_mean_ms": 35 + delta if delta is not None else None}}
            for key, delta in (("native1", 0), ("native2", 0), ("late1", effect), ("late2", effect))
        }
        return dict(
            seed=seed,
            owner=4,
            suffix=length,
            arms=arms,
            comparisons={
                key: {"same_inputs": {"append": True}}
                for key in ("native1_vs_late1", "native2_vs_late2", "native1_vs_native2", "late1_vs_late2")
            },
        )

    def test_match_lengths_before_taking_the_median(self):
        rows = [
            self.block(1, 4096, -1),
            self.block(2, 4096, -10),
            self.block(3, 4096, -5),
            self.block(2, 8192, -9),
            self.block(3, 8192, -30),
            self.block(1, 8192, -3),
        ]
        # The paired changes are -2, +1, -25. Subtracting independent medians would give -4.
        self.assertEqual(
            length_effect(rows, "late", "bg_tpot_mean_ms"),
            dict(n=3, median_delta=-2, more_favorable_at_8192=2),
        )
        with self.assertRaises(ValueError):
            length_effect(rows[:-1], "late", "bg_tpot_mean_ms")
        with self.assertRaises(ValueError):
            length_effect([*rows, rows[0]], "late", "bg_tpot_mean_ms")
        rows[0]["comparisons"]["native1_vs_late1"]["same_inputs"]["append"] = False
        rows[1]["arms"]["native2"]["timing"]["bg_tpot_mean_ms"] = None
        self.assertEqual(length_effect(rows, "late", "bg_tpot_mean_ms")["n"], 1)
