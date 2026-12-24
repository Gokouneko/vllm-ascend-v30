# SPDX-License-Identifier: Apache-2.0
"""Check G5.19 timing alignment, paired filtering and archive safety without an NPU."""

import io
import tempfile
import unittest
from contextlib import redirect_stderr
from pathlib import Path
from unittest.mock import patch

import g519_window
import review_g518
from g5_plan import save


def _trace():
    # The append is sent in the gap before token 32. The mixed step samples token 34.
    times = [i * 1_000_000 + (8_000_000 if i >= 34 else 0) for i in range(128)]
    bg = dict(
        ok=True,
        index=0,
        prompt_tokens=1,
        prompt_ids=[567],
        output_ids=list(range(128)),
        n_tokens=128,
        chunks=[[t, 1] for t in times],
        send_ns=0,
        first_ns=0,
        last_ns=times[-1],
        done_ns=times[-1],
    )
    worker = dict(decode_lengths=[35], decode_ids=[33], top1=[34, 999])
    turns = dict(append=dict(send_ns=31_500_000, first_ns=43_000_000), bg=[bg])
    return worker, turns, dict(bg_tpot_mean_ms=135 / 127, bg_pre16_ms=1.0)


class TestTiming(unittest.TestCase):
    def test_mixed_gap_ends_at_sampled_token(self):
        worker, turns, timing = _trace()
        result = g519_window.aligned(worker, turns, timing)
        row = result["timing"]
        self.assertEqual(result["coverage"]["first_position"], 34)
        self.assertEqual(result["coverage"]["peak_matches"], 1)
        self.assertEqual(row["mixed_gap_ms"], 9)
        self.assertEqual((row["mixed16_excess_ms"], row["mixed32_excess_ms"]), (0.5, 0.25))
        self.assertEqual(row["next1_15_ms"], 1)
        self.assertEqual(row["mixed_share_ms"], 8 / 127)
        self.assertEqual(row["outside_share_ms"], 0)
        with self.assertRaisesRegex(ValueError, "TPOT"):
            g519_window.aligned(worker, turns, dict(timing, bg_tpot_mean_ms=1))
        with self.assertRaisesRegex(ValueError, "baseline"):
            g519_window.aligned(worker, turns, dict(timing, bg_pre16_ms=2))

    def test_disjoint_contributions(self):
        values = [2.0] * 127
        for i, extra in ((32, 5), (33, 8), (48, 3), (49, 9), (65, 6), (66, 1)):
            values[i] += extra
        row = g519_window._stream_metrics(values, 31, 33)
        self.assertEqual(row["mixed_share_ms"], 8 / 127)
        self.assertEqual(row["next31_share_ms"], 12 / 127)
        self.assertEqual(row["outside_share_ms"], 12 / 127)
        self.assertAlmostEqual(row["tpot_ms"], 2 + 32 / 127)

    def test_no_imputed_gaps_or_guessed_runner_position(self):
        worker, turns, timing = _trace()
        for positions, reason in (([33, 34], "ambiguous_position"), ([120], "incomplete"), ([4], "incomplete")):
            with patch.object(g519_window, "candidates", return_value=[dict(position=p) for p in positions]):
                result = g519_window.aligned(worker, turns, timing)
                self.assertEqual(result["coverage"]["missing"], {reason: 1})
                self.assertTrue(all(x is None for x in result["timing"].values()))
        with patch.object(g519_window, "candidates", return_value=[dict(position=34), dict(position=34)]):
            self.assertEqual(g519_window.aligned(worker, turns, timing)["coverage"]["aligned"], 1)
        stream = turns["bg"][0]
        stream["chunks"][1:3] = [[2_000_000, 2]]
        result = g519_window.aligned(worker, turns, timing)
        self.assertEqual(result["coverage"]["missing"], {"merged": 1})
        self.assertIsNone(result["timing"]["mixed_gap_ms"])


class TestReview(unittest.TestCase):
    def test_paired_targets_count_each_input_once(self):
        diff = dict(turn="reuse", visible_equal=False, answer_complete=True)
        case = dict(changes={f"native{i}_vs_stock{i}": [diff] for i in (1, 2)}, comparisons={})
        for a, b in (("native1", "stock1"), ("native2", "stock2"), ("native1", "native2"), ("stock1", "stock2")):
            case["comparisons"][f"{a}_vs_{b}"] = dict(same_inputs=dict(reuse=True), eligible=dict(reuse=True))

        def score():
            return review_g518._targets([case], "native", "stock", "reuse")

        self.assertEqual(
            score(), dict(inputs=1, comparable=1, eligible=1, changed=1, visible_changed=1, without_common_six_digits=0)
        )
        case["comparisons"]["native2_vs_stock2"]["eligible"]["reuse"] = False
        self.assertEqual((score()["eligible"], score()["changed"]), (0, 1))
        case["comparisons"]["stock1_vs_stock2"]["same_inputs"]["reuse"] = False
        self.assertEqual((score()["comparable"], score()["changed"]), (0, 0))

    def test_require_original_summary_and_new_output(self):
        with tempfile.TemporaryDirectory() as path:
            root = Path(path)
            summary = root / "summary.json"
            save(summary, dict(status="G518_REVIEW"))
            old = summary.read_bytes()
            with (
                patch.object(review_g518.g518_verify, "verify", return_value=dict(status="G518_PASS")),
                self.assertRaisesRegex(ValueError, "differs"),
            ):
                review_g518.review(root)
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                review_g518.main([path, "--out", str(summary)])
            self.assertEqual(summary.read_bytes(), old)
