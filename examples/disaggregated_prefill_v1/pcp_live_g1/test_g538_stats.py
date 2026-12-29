# SPDX-License-Identifier: Apache-2.0
"""Exercise matched length comparisons and exclusions with synthetic CPU records."""

import json
import unittest
from itertools import product

from g5_sweeps import CONTROL_SEED, MOE_LENGTHS
from g533_windows import WIDTHS
from g538_stats import PAIRS, PRE, SLOTS, TPOT, review, summarize, table

LOCAL = {2048: 10, 3072: 12, 4096: 14, 6144: 20, 8192: 30}
PCP = {2048: 8, 3072: 12, 4096: 15, 6144: 19, 8192: 27}


def _arm(slot, seed, length):
    arm = dict(correct=dict(append=True, reuse=True), reuse_leaked=False)
    if slot != "audit":
        tpot = (LOCAL if slot.startswith("native") else PCP)[length]
        _timing(arm, tpot)
        arm["append_prompt_sha256"] = f"seed-{seed}-u{length}"
    return arm


def _timing(arm, tpot):
    peak = tpot * 3
    other = (127 * tpot - peak) / 126
    arm["timing"] = dict(
        bg_tpot_mean_ms=tpot,
        append_ttft_ms=peak + 2,
        warm_ms=4,
        warm_plus_ttft_ms=peak + 6,
        mixed_ms=peak - 1,
        exchange_ms=1,
        bg_peak_mean_ms=peak,
        bg_peak_contribution_ms=peak / 127,
        bg_other_contribution_ms=tpot - peak / 127,
        bg_pre16_ms=other,
        bg_post_mean_ms=other,
        bg_event16_ms=(peak + other * 15) / 16,
    )
    arm["windows"] = dict(dict.fromkeys(WIDTHS, other), peak=peak)


def _cases(lengths=MOE_LENGTHS, *, smoke=False):
    cells = []
    loads, owners, iterations = ((4,), (7,), (1,)) if smoke else ((4, 16), (4, 7), range(1, 7))
    for load, length, owner, i in product(loads, lengths, owners, iterations):
        seed = CONTROL_SEED + i
        cells.append(
            dict(
                background=load,
                suffix=length,
                owner=owner,
                iteration=i,
                seed=seed,
                history_and_background_sha256=f"history-{seed}-{load}",
                order="BAAB" if i % 2 else "ABBA",
                arms={k: _arm(k, seed, length) for k in (*SLOTS, "audit")},
                comparisons={
                    f"{a}_vs_{b}": dict(
                        same_inputs=dict(append=True, reuse=True),
                        eligible=dict(append=True, reuse=True),
                        same_outputs=True,
                        first_changes=[],
                    )
                    for a, b in PAIRS
                },
            )
        )
    return cells


def _single_owner_report(lengths, *, four_streams, blocks):
    from test_g536 import receipt

    loads = (4,) if four_streams else (4, 16)
    cases = [dict(c, owner=11) for c in _cases(lengths) if c["owner"] == 7 and c["background"] in loads]
    execution = []

    def append(load, tokens):
        row = receipt(dict(owner=11, background=load, index=len(execution)), True, four_streams)
        row["mixed_tokens"] = load + tokens
        execution.append(row)

    for length, load in product(reversed(lengths), reversed(loads)):
        for _ in range(3):
            append(load, length)
    for c in cases:
        for arm in c["arms"].values():
            arm["index"] = len(execution)
            append(c["background"], c["suffix"])
    append(4, lengths[0])
    profile = dict(four_streams=four_streams, single_owner=not four_streams)
    return dict(
        summarize(cases, **profile),
        smoke=False,
        g538_four_streams=four_streams,
        g538_single_owner=not four_streams,
        devices=[6, 7, 10, 11],
        memory=dict(
            owners=[11], owner_blocks=blocks, helper_blocks=132, block_bytes=12 << 20, hccl_mb=80, audit_reference="cpu"
        ),
        lengths=list(lengths),
        execution=execution,
        trials=len(execution),
        warmup_trials=3 * len(loads) * len(lengths),
        timing_trials=4 * len(cases),
        audit_trials=len(cases),
        pcp_trials=2 * len(loads) * len(lengths) + 3 * len(cases) + 1,
        drain_trials=1,
        groups_closed=1,
    )


class TestLengthStats(unittest.TestCase):
    def test_single_initiator_profiles(self):
        for lengths, four, blocks, total in (
            (MOE_LENGTHS, True, 148, 166),
            ((2048, 6144), True, 132, 67),
            ((2048, 3072, 4096, 6144), False, 168, 265),
            ((8192,), False, 184, 67),
        ):
            with self.subTest(four=four, lengths=lengths):
                report = _single_owner_report(lengths, four_streams=four, blocks=blocks)
                self.assertEqual(report["trials"], total)
                self.assertIn("Best observed reduction", review(json.loads(json.dumps(report))))
                self.assertEqual(set(report["by_background"]), {"4"} if four else {"4", "16"})
                for block in report["by_background"].values():
                    self.assertEqual(block["matched_seeds"], list(range(39987, 39993)))
                    for cell in block["by_length"].values():
                        self.assertEqual(set(cell["by_owner"]), {"11"})
                        self.assertEqual(cell["timing"][TPOT]["pairs"], 12)
                for change in (
                    dict(g538_single_owner=four),
                    dict(g538_four_streams=not four),
                    dict(devices=[11, 7, 10, 6]),
                    dict(memory=dict(report["memory"], owner_blocks=blocks - 1)),
                    dict(timing_trials=0),
                    dict(execution=report["execution"][:-1]),
                ):
                    with self.assertRaises(ValueError):
                        review(dict(report, **change))
                report["execution"][-1]["captured"] = [4, 5, 16, 17] if four else [4, 5]
                with self.assertRaisesRegex(ValueError, "execution mode"):
                    review(report)

    def test_single_owner_cannot_be_smoke_or_incomplete(self):
        cases = [c for c in _cases((2048,)) if c["owner"] == 7]
        for options in (dict(four_streams=True), dict(single_owner=True)):
            with self.assertRaises(ValueError):
                summarize(_cases((2048,), smoke=True), "G538_SMOKE", **options)
            with self.assertRaises(ValueError):
                summarize(cases[1:], **options)
        with self.assertRaises(ValueError):
            summarize(cases, four_streams=True)
        with self.assertRaises(ValueError):
            summarize(cases, single_owner=True, four_streams=True)

    def test_offline_table_matches_cases(self):
        report = dict(summarize(_cases()), smoke=False, lengths=list(MOE_LENGTHS))
        self.assertIn("ms/token=[8192]   percent=[2048]", review(json.loads(json.dumps(report))))
        report["by_background"]["16"]["by_length"]["8192"]["timing"][TPOT]["mean_ms"]["native"] = 0
        with self.assertRaisesRegex(ValueError, "differs"):
            review(report)

    def test_common_seeds_and_best_lengths(self):
        cases = _cases()
        cases.reverse()
        report = summarize(cases)
        self.assertEqual(report["status"], "G538_REVIEW")
        self.assertIn("-20.00%", table(report))
        self.assertEqual(len(report["cases"]), 120)
        json.dumps(report, allow_nan=False)
        for block in report["by_background"].values():
            self.assertEqual(block["best_observed"], dict(absolute_tokens=[8192], relative_tokens=[2048]))
            cell = block["by_length"]["2048"]
            t = cell["timing"][TPOT]
            self.assertEqual(t["mean_ms"], dict(native=10, pcp=8))
            self.assertEqual(t["change_pct"], -20)
            self.assertEqual(t["delta_ms"], dict(mean=-2, median=-2, faster_pairs=24, faster_seeds=6))
            self.assertEqual(cell["by_owner"]["4"]["timing"][TPOT]["pairs"], 12)
            self.assertEqual(cell["timing"]["warm_plus_ttft_ms"]["mean_ms"], dict(native=36, pcp=30))
            self.assertEqual(cell["paired_scores"]["append"]["both_correct"], 24)

    def test_symmetry_and_weights(self):
        cases = _cases((2048,))
        _timing(cases[0]["arms"]["pcp2"], 20)
        cell = summarize(cases)["by_background"]["4"]["by_length"]["2048"]
        delta = cell["timing"][TPOT]["delta_ms"]
        self.assertEqual(delta, dict(mean=-1.5, median=-2, faster_pairs=23, faster_seeds=5))
        self.assertEqual(cell["by_owner"]["4"]["timing"][TPOT]["change_pct"], -10)
        self.assertEqual(cell["by_owner"]["7"]["timing"][TPOT]["change_pct"], -20)

    def test_shared_exclusions_and_reuse(self):
        cases = _cases((2048, 3072))
        for slot in SLOTS:
            cases[0]["arms"][slot]["append_prompt_sha256"] = "other-owner"
        cases[1]["comparisons"]["pcp1_vs_pcp2"]["same_inputs"]["append"] = False
        cases[2]["arms"]["native1"]["reuse_leaked"] = True
        cases[2]["arms"]["pcp1"]["correct"]["append"] = False
        pair = cases[2]["comparisons"]["native1_vs_pcp1"]
        pair.update(same_outputs=False, first_changes=[dict(turn="bg"), dict(turn="append")])
        cases[3]["comparisons"]["native2_vs_pcp2"]["same_inputs"]["reuse"] = False
        report = summarize(cases)
        block = report["by_background"]["4"]
        self.assertEqual(block["excluded_seeds"], {"39987": [2048], "39988": [2048]})
        for cell in block["by_length"].values():
            self.assertEqual(cell["timing"][TPOT]["n"], 4)
            self.assertEqual(cell["timing"][TPOT]["pairs"], 16)
        scores = block["by_length"]["2048"]["paired_scores"]
        self.assertEqual((scores["append"]["n"], scores["append"]["lost"], scores["append"]["changed"]), (24, 1, 1))
        self.assertEqual(scores["reuse"]["excluded"], 2)
        self.assertEqual(scores["background"], dict(n=96, excluded=0, changed=1))
        self.assertFalse(report["by_background"]["16"]["excluded_seeds"])

    def test_incomplete_window_keeps_endpoint(self):
        cases = _cases((2048, 8192))
        arm = cases[0]["arms"]["pcp1"]
        arm["timing"][PRE] = None
        arm["windows"] = dict(excluded="Merged SSE")
        block = summarize(cases)["by_background"]["4"]
        self.assertEqual(block["missing_window_seeds"], [39987])
        for cell in block["by_length"].values():
            t = cell["timing"]
            self.assertEqual((t[TPOT]["n"], t["partition_tpot_ms"]["n"]), (6, 5))
            self.assertEqual(t[PRE]["missing_seeds"], [39987])
            self.assertAlmostEqual(
                t["partition_tpot_ms"]["delta_ms"]["mean"],
                t["bg_peak_contribution_ms"]["delta_ms"]["mean"] + t["bg_other_contribution_ms"]["delta_ms"]["mean"],
            )

    def test_smoke_partial_no_gain_and_ties(self):
        cases = _cases((8192,), smoke=True)
        report = summarize(cases, "G538_SMOKE")
        self.assertEqual(report["status"], "G538_SMOKE_REVIEW")
        self.assertEqual(report["by_background"]["4"]["by_length"]["8192"]["timing"][TPOT]["pairs"], 2)
        block = summarize(_cases((3072, 4096)))["by_background"]["4"]
        self.assertEqual(block["best_observed"], dict(absolute_tokens=[], relative_tokens=[]))
        cases = _cases((2048, 3072))
        for c in cases:
            if c["suffix"] == 3072:
                for slot in ("pcp1", "pcp2"):
                    _timing(c["arms"][slot], 10)
        self.assertEqual(summarize(cases)["by_background"]["4"]["best_observed"]["absolute_tokens"], [2048, 3072])

    def test_changed_prime_across_lengths(self):
        cases = _cases((2048, 8192), smoke=True)
        cases[0]["history_and_background_sha256"] = "other"
        report = summarize(cases, "G538_SMOKE")
        self.assertEqual(report["by_background"]["4"]["matched_seeds"], [])
        self.assertEqual(table(report).count("no matched inputs"), 2)

    def test_no_matching_seeds(self):
        cases = _cases((2048, 8192))
        for c in cases:
            if c["suffix"] == 8192:
                c["arms"]["pcp1"]["append_prompt_sha256"] = "different"
        block = summarize(cases)["by_background"]["4"]
        self.assertEqual(block["matched_seeds"], [])
        self.assertIsNone(block["by_length"]["2048"]["timing"][TPOT]["change_pct"])
        self.assertEqual(block["best_observed"]["absolute_tokens"], [])
        json.dumps(block, allow_nan=False)

    def test_fail_closed(self):
        cases = _cases((4096,))
        for bad in (
            [],
            cases[1:],
            [*cases, cases[0]],
            [dict(cases[0], seed=1), *cases[1:]],
            [dict(cases[0], order="ABBA"), *cases[1:]],
            [dict(c, suffix=1280) for c in cases],
        ):
            with self.assertRaises(ValueError):
                summarize(bad)
        cases[0]["arms"]["pcp1"]["timing"][TPOT] = float("nan")
        with self.assertRaisesRegex(ValueError, "metric"):
            summarize(cases)
        _timing(cases[0]["arms"]["pcp1"], 15)
        cases[0]["arms"]["pcp1"]["timing"]["bg_other_contribution_ms"] += 1
        with self.assertRaisesRegex(ValueError, "decomposition"):
            summarize(cases)
        cases[0]["arms"]["native2"]["correct"]["reuse"] = 1
        with self.assertRaisesRegex(ValueError, "score"):
            summarize(cases)
