# SPDX-License-Identifier: Apache-2.0
"""Protocol diagnostics on compact paired G5.40 summaries."""

import csv
import json
import tempfile
import unittest
from pathlib import Path

from g513_plan import ABBA, BAAB
from g540_evening import export_pair
from g540_plan import VALIDATION_BASE, VALIDATION_LENGTHS, VALIDATION_LOADS
from g540_protocols import compare
from g540_stats import summarize
from test_g538_stats import _timing
from test_g540_stats import _cases540


def _report(fixed):
    cases = []
    for seed in range(39987, 39993):
        arms = {"audit": {}}
        for slot in ("native1", "native2", "pcp1", "pcp2"):
            arms[slot] = dict(
                append_prompt_sha256=f"prompt-{seed}",
                readback=dict(reuse_hit=12288),
                reuse_leaked=False,
                correct=dict(reuse=not fixed),
            )
        cases.append(dict(seed=seed, arms=arms))
    n = 12 if fixed else 0
    score = dict(n=n, excluded=12 - n, both_correct=0, both_wrong=n, lost=0, gained=0)
    cell = dict(paired_scores=dict(reuse=score))
    return dict(
        status="G540_REVIEW",
        trials=34,
        owner_loads=[24],
        helper_loads=[4],
        lengths=[4096],
        devices=[6, 7, 10, 11],
        checkpoint={"name": "qwen"},
        fixed_reuse=fixed,
        cases=cases,
        by_background={"24": dict(by_helper_load={"4": dict(by_length={"4096": cell})})},
    )


class TestProtocols(unittest.TestCase):
    def test_matched_directions_and_distinct_denominators(self):
        fixed, actual = _report(True), _report(False)
        fixed["cases"][0]["arms"]["native1"]["append_emitted_reuse_answer"] = True
        actual["cases"][0]["arms"]["native1"]["reuse_leaked"] = True
        actual["cases"][0]["arms"]["native2"]["correct"]["reuse"] = False
        actual["cases"].reverse()
        result = compare(fixed, actual)
        self.assertNotIn("prompt-", json.dumps(result))
        b1 = result["by_mode"]["B1"]
        self.assertEqual(b1["fixed"], dict(n=12, correct=0, leaked=0))
        self.assertEqual(b1["conversation"], dict(n=11, correct=10, leaked=1))
        self.assertEqual(
            b1["intersection"],
            dict(n=11, both_correct=0, both_wrong=1, fixed_only_correct=0, conversation_only_correct=10),
        )
        self.assertEqual(result["by_mode"]["PCP4"]["intersection"]["conversation_only_correct"], 12)
        self.assertEqual(result["strict_pairs"]["conversation"]["excluded"], 12)
        self.assertEqual(result["strict_pairs"]["fixed"]["both_wrong"], 12)

    def test_reject_unmatched_runs(self):
        fixed, actual = _report(True), _report(False)
        with self.assertRaises(ValueError):
            compare(actual, fixed)
        arm = actual["cases"][2]["arms"]["pcp2"]
        arm["readback"]["reuse_hit"] = 8192
        with self.assertRaisesRegex(ValueError, "reuse hit"):
            compare(fixed, actual)
        arm["readback"]["reuse_hit"] = 12288
        arm["append_prompt_sha256"] = "mismatch"
        with self.assertRaisesRegex(ValueError, "Append input"):
            compare(fixed, actual)
        actual["cases"][2]["seed"] = 39987
        with self.assertRaisesRegex(ValueError, "six G5.40 seeds"):
            compare(fixed, actual)


def _validation(owner, reverse):
    cases = []
    for case in _cases540(lengths=VALIDATION_LENGTHS, helpers=VALIDATION_LOADS):
        if case["background"] != 4:
            continue
        i = case["iteration"]
        abba = ((i + VALIDATION_LENGTHS.index(case["suffix"])) % 2 == 1) != reverse
        case.update(background=owner, seed=VALIDATION_BASE + i, order="ABBA" if abba else "BAAB")
        for index, slot in enumerate((*(ABBA if abba else BAAB), "audit")):
            arm = case["arms"][slot]
            arm.update(
                index=index,
                reuse_prompt_sha256="f" * 64,
                answer_reuse=True,
                append_emitted_reuse_answer=False,
                readback=dict(reuse_hit=8192 + case["suffix"]),
            )
            if slot != "audit":
                # B1 stays at 10. The two PCP4 orders average 6 and 10 with one losing seed.
                pcp = (15 if i == 1 else 9) if reverse else 6
                _timing(arm, 10 if slot.startswith("native") else pcp)
        case["comparisons"]["native1_vs_pcp1"]["first_changes"] = [{"turn": "append"}]
        cases.append(case)
    args = dict(
        owner_loads=[owner],
        lengths=list(VALIDATION_LENGTHS),
        helper_loads=list(VALIDATION_LOADS),
        seed_base=VALIDATION_BASE,
        answer_reuse=True,
    )
    report = summarize(cases, **args)
    report.update(
        smoke=False,
        devices=[1, 2, 3, 7],
        checkpoint={},
        budget=4224,
        memory={},
        max_model_len=16384,
        gpu_memory_utilization=0.975,
        g540_reverse_arms=reverse,
        **args,
    )
    return report


class TestEvening(unittest.TestCase):
    def _read_pair(self, first, second):
        owner = first["owner_loads"][0]
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            export_pair(first, second, root)
            with (root / f"paired{owner}.csv").open(newline="") as stream:
                rows = list(csv.DictReader(stream))
            return rows, (root / f"policy{owner}.txt").read_text()

    def test_equal_orders_and_stream_weighted_policy(self):
        for owner in (24, 32):
            rows, policy = self._read_pair(_validation(owner, False), _validation(owner, True))
            self.assertEqual(len(rows), 6)
            self.assertEqual([r["fixed_pcp"] for r in rows], ["1", "1", str(int(owner == 32)), "1", "0", "0"])
            for row in rows:
                self.assertEqual(row["status"], "paired", row["reason"])
                h = 3 * int(row["per_helper"])
                base = 10 * owner + 20 * h
                self.assertAlmostEqual(float(row["all_b1_ms"]), base / (owner + h), places=5)
                self.assertAlmostEqual(float(row["all_pcp4_ms"]), (8 * owner + 22 * h) / (owner + h), places=5)
                self.assertAlmostEqual(float(row["first_gain_pct"]), 100 * (4 * owner - 2 * h) / base, places=5)
                self.assertAlmostEqual(float(row["second_gain_pct"]), -200 * h / base, places=5)
                saved = 2.5 if row["tokens"] == "3072" else 1.5
                self.assertAlmostEqual(float(row["abba_gain_pct"]), 100 * (saved * owner - 2 * h) / base, places=5)
                self.assertAlmostEqual(
                    float(row["baab_gain_pct"]), 100 * ((4 - saved) * owner - 2 * h) / base, places=5
                )
                self.assertAlmostEqual(float(row["gain_pct"]), 100 * (2 * owner - 2 * h) / base, places=5)
                self.assertEqual((row["positive_seeds"], row["n_seeds"]), ("5", "6"))
                self.assertEqual((row["append_both_correct"], row["reuse_both_correct"]), ("24", "24"))
                self.assertEqual((row["append_changed"], row["reuse_changed"]), ("12", "0"))
                self.assertEqual(float(row["helper_max_gap_pcp4_ms"]), 88)
                self.assertEqual(float(row["prep_ttft_pcp4_ms"]), 30)
            # The six cells have 66 helper streams in total. Weight by stream count, not by cell.
            streams = 6 * owner + 66
            local = 60 * owner + 20 * 66
            saved = 2 * (2 * owner - 12) + (2 if owner == 32 else 1) * (2 * owner - 24)
            self.assertIn(f"all_off TPOT={local / streams:.4f}", policy)
            self.assertIn(f"all_on TPOT={(48 * owner + 22 * 66) / streams:.4f}", policy)
            self.assertIn(f"fixed TPOT={(local - saved) / streams:.4f}", policy)

    def test_missing_helper_peak_preserves_tpot(self):
        first, second = _validation(24, False), _validation(24, True)
        cell = first["by_background"]["24"]["by_helper_load"]["2"]["by_length"]["3072"]
        cell["helpers"]["max_gap_ms"]["n"] = 5
        rows, policy = self._read_pair(first, second)
        self.assertEqual(rows[0]["status"], "paired")
        self.assertEqual((rows[0]["helper_max_gap_b1_ms"], rows[0]["helper_max_gap_pcp4_ms"]), ("", ""))
        self.assertTrue(rows[1]["helper_max_gap_b1_ms"])
        self.assertIn("fixed TPOT=", policy)

    def test_mismatch_or_missing_cell_blocks_estimate(self):
        first, second = _validation(32, False), _validation(32, True)
        second["cases"][0]["arms"]["pcp2"]["helper_streams"][0]["prompt_sha256"] = "changed"
        second["cases"].pop()
        rows, policy = self._read_pair(first, second)
        self.assertEqual(sum(r["status"] == "paired" for r in rows), 4)
        self.assertEqual([r["all_b1_ms"] for r in rows if r["status"] == "unmatched"], ["", ""])
        self.assertIn("Unavailable", policy)
        self.assertNotIn("TPOT=", policy)

    def test_answer_failure_and_missing_reverse(self):
        first, second = _validation(24, False), _validation(24, True)
        cell = second["by_background"]["24"]["by_helper_load"]["2"]["by_length"]["3072"]
        cell["paired_scores"]["reuse"]["both_correct"] -= 1
        rows, policy = self._read_pair(first, second)
        self.assertEqual((rows[0]["status"], rows[0]["reuse_both_correct"]), ("quality_failed", "23"))
        self.assertIn("Unavailable", policy)
        rows, policy = self._read_pair(first, first)
        self.assertTrue(all(r["status"] == "unmatched" and not r["gain_pct"] for r in rows))
        self.assertIn("Unavailable", policy)


if __name__ == "__main__":
    unittest.main()
