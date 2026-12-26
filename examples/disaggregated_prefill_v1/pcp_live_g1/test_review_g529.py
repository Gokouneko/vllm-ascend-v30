# SPDX-License-Identifier: Apache-2.0
"""Check the reverse run and equal weighting of the two deployment orders."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import review_g529 as review


def _row(a, b):
    return [({"value": a}, ("input",)), ({"value": b}, ("input",))]


class TestG529(unittest.TestCase):
    def test_equal_weight_per_input_and_order(self):
        first = {(4, 100): _row(-5, -3), (7, 200): _row(1, -5)}
        second = {(7, 200): _row(2, 6), (4, 100): _row(-4, -8)}
        result = review._pair(first, second)
        metric = result["overall"]["value"]
        self.assertEqual((metric["n"], metric["forward"], metric["reverse"]), (2, -3, -1))
        self.assertEqual((metric["median_delta"], metric["mean_delta"]), (-2, -2))
        self.assertEqual((metric["faster"], metric["faster_both_orders"], metric["faster_all_four"]), (1, 1, 1))
        self.assertEqual(result["by_owner"]["7"]["value"]["mean_delta"], 1)
        self.assertNotIn("input", json.dumps(result))

    def test_unmatched_inputs_or_incomplete_repeats(self):
        first = {(7, 100): _row(-8, 2)}
        second = {(7, 100): _row(-6, None)}
        metric = review._pair(first, second)["overall"]["value"]
        self.assertEqual(metric["n"], 0)
        self.assertIsNone(metric["median_delta"])
        second[7, 100][0] = ({"value": -6}, ("other",))
        with self.assertRaisesRegex(ValueError, "Input tokens"):
            review._pair(first, second)
        with self.assertRaisesRegex(ValueError, "seed sets"):
            review._pair(first, {(4, 100): _row(0, 1)})

    def test_sensitivity_and_missing_alignment(self):
        gap = dict(exact=True, low_ms=-10, baseline_delta_ms=4)
        a, b = dict(raw=1, post=None), dict(raw=9, post=5)
        self.assertEqual(
            review._delta(a, b, gap), dict(raw=8, post=None, own_ms=-10, common_mean_ms=-4, common_single_ms=-2)
        )
        for invalid in (None, dict(gap, exact=False)):
            self.assertIsNone(review._delta(a, b, invalid)["own_ms"])
            self.assertEqual(review._delta(a, b, invalid)["raw"], 8)

    def test_reverse_launcher_and_failures(self):
        spec = dict(
            model="/local/qwen",
            seed=19886,
            p_device=8,
            devices=[4, 5, 6, 7],
            port=19000,
            kv_port=36000,
            link_port=29587,
        )
        with tempfile.TemporaryDirectory() as tmp, patch("launch_g5.main", return_value=0) as run:
            root = Path(tmp)
            review._launch(spec, root, True)
            argv = run.call_args.args[0]
            self.assertEqual(argv[:3], ["--g527", "--chunks", "2"])
            self.assertEqual(argv[argv.index("--devices") + 1], "4,5,6,7")
            self.assertIn("--dry-run", argv)
            run.return_value = 1
            for status in ("G527_CANDIDATE", "G527_REVIEW"):
                (root / "summary.json").write_text(json.dumps(dict(status=status)))
                review._launch(spec, root, False)
                self.assertNotIn("--dry-run", run.call_args.args[0])
            (root / "summary.json").write_text(json.dumps(dict(status="G527_FAIL")))
            with self.assertRaisesRegex(ValueError, "did not complete"):
                review._launch(spec, root, False)

    def test_refuse_first_run_as_reverse_and_overlapping_paths(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            spec = dict(single=dict(g527=True, deployment_order=review.FORWARD))
            with (
                patch.object(review.g526_verify, "_plans", return_value=(spec, {})),
                self.assertRaisesRegex(ValueError, "order"),
            ):
                review._plan(root, review.REVERSE)
            with self.assertRaisesRegex(ValueError, "separate"):
                review.main(["--first", tmp, "--out", str(root / "child"), "--review-only"])
