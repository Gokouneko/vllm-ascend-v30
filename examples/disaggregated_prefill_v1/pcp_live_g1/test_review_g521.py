# SPDX-License-Identifier: Apache-2.0
"""Exercise G5.21 paired cost sensitivity on synthetic summaries, without model dependencies."""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import review_g521


def _summary():
    summary = dict(
        status="G521_REVIEW",
        trials=215,
        pcp_trials=163,
        warmup_trials=20,
        timing_trials=144,
        audit_trials=48,
        drain_trials=3,
        groups_closed=3,
        prefix_match_basis="tokens",
        devices=[4, 5, 6, 7],
        cases=[],
    )
    orderings = ("NTF", "NFT", "TNF", "TFN", "FNT", "FTN")
    methods = {"N": "native", "T": "two", "F": "four"}
    for i in range(24):
        iteration, k = divmod(i, 4)
        order = orderings[(iteration + (3 if k >= 2 else 0)) % 6]
        suffix = 2048 if i % 2 else 4096
        slots = (
            [methods[c] + "1" for c in order] + [methods[c] + "2" for c in order[::-1]] + ["audit_two", "audit_four"]
        )
        arms = {}
        for j, slot in enumerate(slots):
            width = 2 if "two" in slot else 4 if "four" in slot else 1
            audit = slot.startswith("audit")
            ttft = {"native1": 90, "native2": 110, "two1": 80, "two2": 90, "four1": 50, "four2": 70}.get(slot, 999)
            warm = {1: 2, 2: 22, 4: 42}[width]
            arms[slot] = dict(
                index=20 + i * 8 + j,
                width=width,
                shard=suffix // width,
                prefix_audit=audit,
                hot_method="native" if width == 1 else "gather",
                timing=dict(
                    bg_append_max_gap_ms=ttft - 5,
                    append_ttft_ms=ttft,
                    warm_ms=warm,
                    warm_plus_ttft_ms=ttft + warm,
                    mixed_ms=ttft - 10,
                    kv_exchange_ms=0,
                    exchange_ms=0,
                    mixed_excluding_exchange_ms=ttft - 10,
                    bg_tpot_mean_ms=35,
                    bg_pre16_ms=32 + width,
                    bg_pre_mean_ms=33 - width,
                    full_adjusted_tpot_ms=3 - width,
                    bg_peak_contribution_ms=1,
                    bg_other_contribution_ms=34,
                    session_ms=3000,
                ),
            )
        pairs = [f"{x}1_vs_{x}2" for x in methods.values()]
        pairs += [
            f"{x}{p}_vs_{y}{p}" for x, y in (("native", "two"), ("native", "four"), ("two", "four")) for p in (1, 2)
        ]
        summary["cases"].append(
            dict(
                seed=(19887, 19903, 19921, 19936)[k] + iteration,
                iteration=iteration + 1,
                owner=(7, 5, 4, 6)[k],
                suffix=suffix,
                background=16,
                order=order + order[::-1],
                arms=arms,
                comparisons={pair: dict(same_inputs=dict(append=True, reuse=True)) for pair in pairs},
            )
        )
    return summary


class TestReviewG521(unittest.TestCase):
    def test_repeats_sensitivity_order_and_exclusion(self):
        summary = _summary()
        first = summary["cases"][0]
        first["comparisons"]["native1_vs_two1"]["same_inputs"]["reuse"] = False
        # At 50% the unmodified first repeat ties, while the second improves.
        first["arms"]["two1"]["timing"].update(append_ttft_ms=65, warm_plus_ttft_ms=87)
        result = review_g521.review(summary)["by_length"]["4096"]["native_vs_two"]
        for key, delta in (("0%", -15), ("50%", -5), ("100%", 5)):
            self.assertEqual(result["prefix_cost_sensitivity"][key]["median_delta"], delta)
        half = result["prefix_cost_sensitivity"]["50%"]
        self.assertEqual((half["faster"], half["faster_twice"], half["faster_repeats"]), (12, 1, 13))
        self.assertEqual((half["faster_first"], half["faster_second"]), (1, 12))
        self.assertEqual(result["timing"]["session_ms"]["n"], 11)
        self.assertEqual(result["timing"]["full_adjusted_tpot_ms"]["median_delta"], -1)
        self.assertEqual(result["timing"]["all_pre_adjusted_tpot_ms"]["median_delta"], 1)
        for key in ("native_first", "two_first"):
            self.assertEqual(result["by_first_half_order"][key]["bg_append_max_gap_ms"]["n"], 6)

    def test_pair_before_median(self):
        summary = _summary()
        for i, row in enumerate(summary["cases"]):
            # Across inputs the two marginal medians are equal, but two of three deltas are +10.
            for r in ("1", "2"):
                row["arms"]["two" + r]["timing"]["bg_append_max_gap_ms"] = (10, 20, 30)[i % 3]
                row["arms"]["four" + r]["timing"]["bg_append_max_gap_ms"] = (20, 30, 10)[i % 3]
        result = review_g521.review(summary)["by_length"]["2048"]["two_vs_four"]
        self.assertEqual(result["timing"]["bg_append_max_gap_ms"]["median_delta"], 10)

    def test_reject_invalid_or_mixed_stage(self):
        for path, value in (
            (("status",), "G518_PASS"),
            (("cases", 1, "order"), "FTNNTF"),
            (("cases", 3, "seed"), 19887),
            (("cases", 0, "arms", "two2", "index"), 21),
            (("cases", 0, "arms", "four2", "width"), 2),
            (("cases", 1, "arms", "audit_two", "prefix_audit"), False),
            (("cases", 0, "comparisons", "native2_vs_four2", "same_inputs", "append"), False),
            (("cases", 3, "arms", "four1", "timing", "bg_pre_mean_ms"), float("nan")),
            (("cases", 0, "arms", "native1", "timing", "warm_plus_ttft_ms"), 0),
        ):
            summary = _summary()
            row = summary
            for field in path[:-1]:
                row = row[field]
            row[path[-1]] = value
            with self.subTest(path=path), self.assertRaises(ValueError):
                review_g521.review(summary)

    def test_cli_emits_only_aggregates(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "summary.json"
            path.write_text(json.dumps(_summary(), sort_keys=True))
            cmd = [sys.executable, "-BS", review_g521.__file__, str(path)]
            proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
            self.assertEqual(json.loads(proc.stdout), review_g521.review(_summary()))
            self.assertNotIn("seed", proc.stdout)
            self.assertNotIn("cases", proc.stdout)
            path.write_text("{}")
            failed = subprocess.run(cmd, capture_output=True, text=True)
            self.assertNotEqual(failed.returncode, 0)
            self.assertEqual(failed.stdout, "")
