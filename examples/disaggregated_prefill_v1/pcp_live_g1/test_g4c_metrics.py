# SPDX-License-Identifier: Apache-2.0
"""Check pair-only eligibility, timing directions and diagnostics for the fixed G4C trial."""

from __future__ import annotations

import json
import unittest

from g4_metrics import COLUMNS, FIELDS
from g4_runtime import policy
from g4c_metrics import timing
from test_g4r_positions import _items


def _pairs():
    pairs = []
    for i in range(8):
        left, right = _items("timing", number=i)
        repeat, stream = divmod(i, 2)
        for side, item in enumerate((left, right)):
            item["summary"].update(
                g4c_stream=stream + 1,
                append_arm="L" if side else "B1",
                g4_label="OM" if side else "B1",
                index=2 * i + ((repeat + stream + side + 1) % 2),
                metrics=dict.fromkeys(FIELDS, 10.0 - side),
            )
            item["trace"]["order"] = list(range(16))
        right["summary"]["metrics"].update(d_exchange_ms=i, h_forward_ms=2 * i, h_exchange_ms=1)
        pairs.append((left, right))
    return pairs


class TestG4CTiming(unittest.TestCase):
    def test_orders_and_diagnostics_use_only_original_valid_pairs(self):
        pairs = _pairs()
        pairs[0][1]["mixed"][0]["mixed_positions"] = [2]
        pairs[1][1]["turns"]["bg"][0]["output_ids"][0] = 999999
        result = timing(pairs)
        self.assertFalse(result["unsafe"])
        self.assertEqual(result["outcome"], "lower_in_both_orders")
        self.assertEqual(result["valid"], [3, 4, 5, 6, 7, 8])
        self.assertEqual(result["b1_first"], [3, 6, 7])
        self.assertEqual(result["order_counts"], [3, 3])
        self.assertEqual([r["reason"] for r in result["dropped"]], ["different_position", "changed_before_append"])
        self.assertEqual(result["by_stream"]["1"]["order_counts"], [2, 1])
        self.assertEqual(result["by_stream"]["2"]["valid"], [4, 6, 8])
        row = dict(zip(COLUMNS, result["by_stream"]["2"]["tpot_ms"]))
        self.assertEqual((row["delta_ms"], row["wins"]), (-1, 3))
        self.assertEqual(result["tpot_deltas_ms"], [-1] * 6)
        self.assertEqual(result["candidate_medians"], dict(d_exchange_ms=4.5, h_forward_ms=9, h_exchange_ms=1))
        self.assertEqual(result["branches"]["positions"], dict(same=127, different=1))
        self.assertEqual(result["branches"]["received_before_send"], dict(both=1))
        self.assertEqual(result["branches"]["vs_mixed"], {"before/before": 1})

    def test_missing_order_on_one_input_blocks_even_with_six_valid_pairs(self):
        pairs = _pairs()
        for i in (0, 4):
            pairs[i][1]["summary"]["metrics"][policy.TPOT] = None
        result = timing(pairs)
        self.assertEqual(result["order_counts"], [4, 2])
        self.assertEqual(result["by_stream"]["1"]["order_counts"], [2, 0])
        self.assertEqual(result["outcome"], "insufficient_pairs")
        for _, right in pairs:
            right["mixed"][0]["mixed_positions"] = [2]
        empty = timing(pairs)
        self.assertEqual(empty["outcome"], "insufficient_pairs")
        self.assertEqual(empty["valid"], [])
        self.assertIsNone(empty["metrics"][policy.TPOT])
        self.assertEqual(empty["candidate_medians"], {})

    def test_marginal_reversals_and_ties_are_not_wins(self):
        for field, indices, value, expected in (
            (policy.TPOT, range(8), 12, "tpot_regression"),
            (policy.TPOT, range(8), 10, "tpot_uncertain"),
            (policy.TPOT, (0, 2, 4, 6), 10.5, "tpot_uncertain"),
            (policy.TPOT, (0, 3, 4, 7), 10.5, "tpot_uncertain"),
            (policy.BENEFITS[0], (0, 3, 4, 7), 10, "mixed_step_uncertain"),
        ):
            with self.subTest(field=field, indices=indices, value=value):
                pairs = _pairs()
                for i in indices:
                    pairs[i][1]["summary"]["metrics"][field] = value
                self.assertEqual(timing(pairs)["outcome"], expected)

    def test_changed_output_requires_review_even_when_positions_differ(self):
        pairs = _pairs()
        pairs[0][1]["turns"]["reuse"]["output_ids"][0] = 999999
        pairs[1][1]["turns"]["bg"][3]["output_ids"][1] = 999999
        pairs[1][1]["mixed"][3]["mixed_positions"] = [2]
        result = timing(pairs)
        self.assertTrue(result["unsafe"])
        self.assertEqual(result["outcome"], "accuracy_review")
        self.assertEqual([r["reason"] for r in result["dropped"]], ["target_changed", "background_changed"])
        branches = result["branches"]
        self.assertEqual(branches["changed_by_position"], {"different": 1})
        self.assertEqual(branches["target_changed_pairs"], [1])
        self.assertEqual(branches["vs_mixed"], {"at/before": 1})
        payload = json.dumps(result, separators=(",", ":"))
        self.assertLess(len(payload), 3000)
        for token in ("999999", "private-prompt", "private-output"):
            self.assertNotIn(token, payload)

    def test_non_timing_trials_and_missing_runner_order_rejected(self):
        for phase in ("trace", "warmup"):
            pairs = _pairs()
            pairs[0][0]["summary"]["phase"] = phase
            with self.assertRaises(ValueError):
                timing(pairs)
        pairs = _pairs()
        pairs[0][1]["trace"]["order"] = []
        with self.assertRaises(ValueError):
            timing(pairs)
        pairs = _pairs()
        pairs[0][1]["summary"]["metrics"][policy.TPOT] = float("nan")
        with self.assertRaises(ValueError):
            timing(pairs)
