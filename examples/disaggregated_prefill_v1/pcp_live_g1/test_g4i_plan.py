# SPDX-License-Identifier: Apache-2.0
"""Check G4I order, input identity and the independent received-token gate."""

import argparse
import json
import tempfile
import unittest
from itertools import permutations
from pathlib import Path

import launch_g3
from g2_audit import validate_rows
from g2_client import input_rngs
from g3_plan import suite_trials
from test_g3_sizes import capture_arm


class TestG4IPlan(unittest.TestCase):
    def test_balanced_fixed_shape_and_forced_admission(self):
        parser = argparse.ArgumentParser()
        launch_g3._args(parser, experiment="G4I")
        plan = launch_g3._plan(parser.parse_args([], namespace=argparse.Namespace(model="/m", link_port=29587)))
        sequence = suite_trials(plan)
        self.assertEqual(len(sequence), 39)
        self.assertEqual(sequence[0]["g4f_arm"], "E")
        for i, t in enumerate(sequence):
            self.assertEqual((t["index"], t["cell"], t["pair"]), (i, 0, i // 3))
            self.assertEqual((t["suffix"], t["background"], t["g4c_stream"]), (4096, 16, 2))
            self.assertEqual(t["phase"], "warmup" if i < 3 else "timing")
            expected = ("AUTO", "E") if t["g4f_arm"] == "E" else ("B1", "B1")
            self.assertEqual((t["mode"], t["append_arm"]), expected)
        for start in (3, 21):
            orders = [tuple(t["g4f_arm"] for t in sequence[i : i + 3]) for i in range(start, start + 18, 3)]
            self.assertCountEqual(orders, permutations(("B1", "R", "E")))
        for fields in (dict(g4h=True), dict(accuracy_only=True), dict(backgrounds=[8]), dict(pairs=6)):
            with self.subTest(fields=fields), self.assertRaises(ValueError):
                suite_trials(dict(plan, **fields))
        plan["e_layouts"]["4096/16"]["H"]["down"][0][0] += 1
        with self.assertRaises(ValueError):
            suite_trials(plan)

    def test_old_32_token_capture_has_correct_prompts_but_fails_the_new_gate(self):
        config = dict(
            seed=19884,
            background=16,
            bg_output=128,
            model="/m",
            d_device=9,
            helper_device=10,
            experiment="G4H",
            g4c_stream=2,
        )
        with tempfile.TemporaryDirectory() as root:
            folder = Path(root) / "B1"
            capture_arm(folder, config, 4096)
            rows = [json.loads(line) for line in (folder / "requests.jsonl").read_text().splitlines()]
            with self.assertRaisesRegex(ValueError, "did not span the append"):
                validate_rows(rows, dict(config, experiment="G4I"), "B1")
        for seed, stream in ((19884, 1), (19885, 2)):
            with self.assertRaises(ValueError):
                input_rngs(seed, stream, "G4I")
