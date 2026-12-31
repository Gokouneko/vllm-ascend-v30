# SPDX-License-Identifier: Apache-2.0
"""Synthetic G5.40 timing, quality and input-pairing tests, with no model or devices."""

import json
import unittest
from copy import deepcopy
from unittest.mock import patch

import review_g540_order
from g513_plan import ABBA, BAAB
from g540_stats import TPOT, _legacy_sum, helper_impact, impact, reuse_breakdown, review, seed_impact, summarize, table
from test_g538_stats import _cases, _timing

HELPERS = (0, 1, 4)


def _stream(seed, device, index, native):
    tpot = 20 if native else 20 + device
    return dict(
        device=device,
        index=index,
        prompt_sha256=f"prompt-{seed}-{device}-{index}",
        output_sha256="answer",
        tpot_ms=tpot,
        max_gap_ms=tpot * 4,
        first_ns=1,
        last_ns=1 + tpot * 127 * 10**6,
        before=12,
    )


def _cases540(smoke=False, lengths=(2048,), helpers=HELPERS):
    rows = []
    for n in helpers:
        for c in _cases(lengths, smoke=smoke):
            if c["owner"] != 7:
                continue
            c["helper_load"] = n
            for slot, arm in c["arms"].items():
                arm["helper_streams"] = [
                    _stream(c["seed"], d, i, slot.startswith("native")) for d in (1, 2, 3) for i in range(n)
                ]
            rows.append(c)
    return rows


def _report(rows, smoke=False, lengths=(2048,), helpers=HELPERS):
    spec = dict(lengths=lengths, helper_loads=helpers)
    return dict(summarize(rows, "G540_SMOKE" if smoke else "G540", **spec), smoke=smoke, **spec)


def _cell(report, load=4, count=1, length=2048):
    return report["by_background"][str(load)]["by_helper_load"][str(count)]["by_length"][str(length)]


class TestG540Stats(unittest.TestCase):
    @patch("review_g540_order.stats.review")
    def test_opposite_orders_match_inputs_and_count_each_seed_once(self, verify):
        first = _report(_cases540(helpers=(1,)), helpers=(1,))
        first.update(
            answer_reuse=True,
            devices=[1, 2, 3, 7],
            checkpoint={},
            memory={},
            budget=8192,
            max_model_len=16384,
            gpu_memory_utilization=0.975,
            owner_loads=[4, 16],
        )
        second = deepcopy(first)
        for report, reverse in ((first, False), (second, True)):
            for case in report["cases"]:
                abba = (case["order"] == "ABBA") != reverse
                case["order"] = "ABBA" if abba else "BAAB"
                for i, slot in enumerate((*(ABBA if abba else BAAB), "audit")):
                    case["arms"][slot].update(index=i, reuse_prompt_sha256="reuse")
                if reverse:
                    for slot in ("pcp1", "pcp2"):
                        _timing(case["arms"][slot], 6)
        second["cases"].reverse()
        result = review_g540_order.compare(first, second, 4, 1, 2048)
        self.assertEqual(verify.call_count, 2)
        self.assertEqual((len(result["by_seed"]), result["positive_seeds"]), (6, 6))
        self.assertAlmostEqual(result["local_ms"], 100 / 7)
        self.assertAlmostEqual(result["pcp_ms"], 94 / 7)
        self.assertAlmostEqual(result["gain_pct"], 6)
        with self.assertRaisesRegex(ValueError, "Expected six cases"):
            review_g540_order.compare(first, second, 4, 5, 2048)
        with self.assertRaisesRegex(ValueError, "not reversed"):
            review_g540_order.compare(first, first, 4, 1, 2048)
        with self.assertRaisesRegex(ValueError, "Deployment"):
            review_g540_order.compare(first, dict(second, budget=4224), 4, 1, 2048)
        case = next(c for c in second["cases"] if c["background"] == 4)
        with patch.dict(case["arms"]["native1"], index=10), self.assertRaisesRegex(ValueError, "indices"):
            review_g540_order.compare(first, second, 4, 1, 2048)
        with (
            patch.dict(case["arms"]["pcp1"]["helper_streams"][0], prompt_sha256="different"),
            self.assertRaisesRegex(ValueError, "Inputs differ"),
        ):
            review_g540_order.compare(first, second, 4, 1, 2048)

    def test_legacy_stream_sum_requires_a_complete_exact_match(self):
        rows = _cases540(smoke=True, helpers=[4])
        for row in rows:
            for slot in ("native1", "native2"):
                for stream in row["arms"][slot]["helper_streams"]:
                    stream.update(tpot_ms=75.123, last_ns=1 + 75123000 * 127)
        options = dict(lengths=[2048], helper_loads=[4])
        archived = summarize(rows, "G540_SMOKE", **options, stream_sum=_legacy_sum)
        current = summarize(rows, "G540_SMOKE", **options)
        key = "net_saved_stream_ms_per_token"
        net = _cell(archived, count=4)[key]
        new_net = _cell(current, count=4)[key]
        self.assertNotEqual(net["mean"], new_net["mean"])
        archived.update(**options, smoke=True, warmup=[], drain=[], execution=[])
        with patch("g540_stats._receipts"):
            self.assertIn("comparable=2 excluded=0 both_wrong=0", review(archived))
            net["mean"] = new_net["mean"]
            with self.assertRaisesRegex(ValueError, "differs"):
                review(archived)

    def test_exclusions_are_mutually_exclusive(self):
        cases = _cases540(helpers=(0,))[:2]
        for case in cases:
            case["comparisons"]["native1_vs_pcp1"]["same_inputs"]["reuse"] = False
        cases[0]["arms"]["pcp2"]["reuse_leaked"] = True
        cases[1]["arms"]["native1"]["reuse_leaked"] = True
        self.assertEqual(reuse_breakdown(cases), dict(different=1, both=1, leaked=1, matched=1))

    def test_weighted_impact_and_missing_helper_gap(self):
        cases = _cases540()
        lines = impact(_report(cases)).splitlines()
        self.assertEqual(lines[3].split()[3:5], ["10.000/8.000", "+20.00%"])
        self.assertEqual(
            lines[5].split()[3:], ["17.500/18.500", "-5.71%", "+8.00", "+24.00", "-0.57", "-15.43", "-16.00"]
        )
        row = next(c for c in cases if c["helper_load"] == 4)
        row["arms"]["pcp1"]["helper_streams"][0]["max_gap_ms"] = None
        self.assertEqual(impact(_report(cases)).splitlines()[5].split()[-3:], ["-", "-", "-16.00"])

    def test_device_costs_use_matched_pauses_and_keep_incomplete_peaks_separate(self):
        cases = _cases540(helpers=(3,))
        for case in cases:
            for i in (1, 2):
                case["arms"][f"pcp{i}"]["helper_probes"] = [dict(device=d, pause_ms=100 * d + i) for d in (1, 2, 3)]
        cases[0]["arms"]["pcp1"]["helper_streams"][0]["max_gap_ms"] = None
        report = _report(cases, helpers=(3,))
        lines = helper_impact(report).splitlines()
        self.assertEqual(lines[3], "4 3 2048 D1 6 20.000/21.000 +1.000 - - 101.500")
        self.assertEqual(lines[4], "4 3 2048 D2 6 20.000/22.000 +2.000 +0.063 +1.937 201.500")
        cases[0]["arms"]["pcp1"]["helper_probes"].pop()
        with self.assertRaisesRegex(ValueError, "helper pauses"):
            helper_impact(report)

    def test_seed_impact_uses_both_repeats_and_recomputes_the_ratio(self):
        rows = _cases540()
        first = next(c for c in rows if c["background"] == 4 and c["helper_load"] == 0)
        _timing(first["arms"]["native1"], 30)
        _timing(first["arms"]["pcp2"], 12)
        lines = [line.split() for line in seed_impact(_report(rows)).splitlines()[3:]]
        self.assertEqual(len(lines), 36)
        self.assertEqual(lines[0][5:], ["20.000/10.000", "+50.000%", "1/2", "+20.000%"])
        self.assertEqual(lines[1][-1], "+30.000%")
        self.assertEqual(lines[12][5:], ["17.500/18.500", "-5.714%", "0/2", "-5.714%"])
        smoke = _report(_cases540(smoke=True), smoke=True)
        self.assertTrue(all(row.endswith(" -") for row in seed_impact(smoke).splitlines()[3:]))

    def test_assistant_cost_can_reverse_the_decision(self):
        report = _report(_cases540())
        self.assertEqual(report["status"], "G540_REVIEW")
        self.assertIsNone(_cell(report, count=0)["helpers"])
        self.assertEqual(_cell(report, count=0)["net_saved_stream_ms_per_token"]["mean"], 8)
        self.assertTrue(_cell(report)["timing_candidate"])
        for load, net in ((4, -16), (16, 8)):
            cell = _cell(report, load, 4)
            self.assertEqual(cell["timing"][TPOT]["mean_ms"], dict(native=10, pcp=8))
            self.assertEqual(cell["net_saved_stream_ms_per_token"]["mean"], net)
            self.assertEqual(cell["net_saved_stream_ms_per_token"]["positive_seeds"], 6 if net > 0 else 0)
            self.assertEqual(cell["timing_candidate"], net > 0)
            h = cell["helpers"]
            self.assertEqual(h["tpot_ms"]["mean_ms"], dict(native=20, pcp=22))
            self.assertEqual(h["max_gap_ms"]["mean_ms"], dict(native=80, pcp=88))
            self.assertEqual((h["tpot_ms"]["n"], h["tpot_ms"]["pairs"]), (6, 12))
            self.assertEqual((h["output_pairs"], h["changed"]), (144, 0))
            self.assertEqual(h["worst_device"], "3")
        compact = json.loads(json.dumps(report))
        self.assertIn("D3 20.000/23.000", table(compact))
        self.assertEqual(compact["by_background"]["4"]["by_helper_load"]["4"]["candidate_lengths"], [])
        self.assertEqual(compact["by_background"]["16"]["by_helper_load"]["4"]["candidate_lengths"], [2048])
        _cell(compact)["timing_candidate"] = False
        with self.assertRaisesRegex(ValueError, "differs"):
            review(compact)

    def test_repeats_and_audit_have_distinct_roles(self):
        rows = _cases540()
        c = next(c for c in rows if c["helper_load"] == 1)
        for slot, value in (("pcp1", 25), ("audit", 120)):
            stream = c["arms"][slot]["helper_streams"][0]
            stream.update(tpot_ms=value, last_ns=1 + value * 127 * 10**6)
        costs = _cell(_report(rows))["net_saved_stream_ms_per_token"]
        # First repeat lost two stream-ms/token, second gained two. This seed ties.
        self.assertEqual(costs["by_seed"][str(c["seed"])], 0)
        self.assertEqual(costs["positive_seeds"], 5)
        self.assertAlmostEqual(costs["mean"], 10 / 6)

    def test_loaded_helpers_use_their_own_owner_gain(self):
        helpers = (0, 4, 8, 16, 24)
        rows = _cases540(helpers=helpers)
        for c in rows:
            if c["helper_load"] == 16:
                for arm in ("pcp1", "pcp2"):
                    _timing(c["arms"][arm], 9)
        report = _report(rows, helpers=helpers)
        text = table(report)
        for count, gain in ((4, 32), (8, 32), (16, 16), (24, 32)):
            cell = _cell(report, 16, count)
            self.assertEqual(cell["net_saved_stream_ms_per_token"]["mean"], gain - 3 * count * 2)
            self.assertEqual(cell["helpers"]["output_pairs"], 12 * 3 * count)
            line = next(row for row in text.splitlines() if row.split()[:3] == ["16", str(count), "2048"])
            self.assertIn(f"+2.000/{gain / (3 * count):+.3f}", line)
            self.assertEqual(cell["timing_candidate"], count == 4)

    def test_smoke_does_not_suggest_activation(self):
        rows = _cases540(smoke=True, helpers=(1,))
        report = _report(rows, smoke=True, helpers=(1,))
        self.assertIsNone(_cell(report)["timing_candidate"])
        self.assertEqual(_cell(report)["net_saved_stream_ms_per_token"]["n"], 1)
        self.assertNotIn("candidate", table(report))
        self.assertIn("1 combination (fixed tokens=2048, owner=4, per-helper=1)", table(report))

    def test_three_factor_coverage_and_candidates(self):
        lengths = (2048, 3072, 4096)
        rows = _cases540(lengths=lengths)
        for c in rows:
            for arm in ("pcp1", "pcp2"):
                _timing(c["arms"][arm], c["arms"]["native1"]["timing"][TPOT] - 2)
            if (c["background"], c["helper_load"], c["suffix"]) == (16, 1, 3072):
                c["arms"]["pcp1"]["correct"]["reuse"] = False
        text = table(_report(rows, lengths=lengths))
        self.assertIn("18 combinations (all three factors vary)", text)
        self.assertIn("prep+TTFT", text)
        self.assertIn("owner=4  helper=0 [2048, 3072, 4096]  helper=1 [2048, 3072, 4096]  helper=4 []", text)
        self.assertIn("owner=16  helper=0 [2048, 3072, 4096]  helper=1 [2048, 4096]  helper=4 [2048, 3072, 4096]", text)

    def test_cross_cell_exclusion(self):
        rows = _cases540(lengths=(2048, 3072))
        arm = next(c for c in rows if c["helper_load"] == 1)["arms"]["native1"]
        arm["helper_streams"][0]["prompt_sha256"] = "different"
        report = _report(rows, lengths=(2048, 3072))
        self.assertIn("different_helper_inputs", report["review_reasons"])
        self.assertEqual(_cell(report, count=0, length=3072)["timing"][TPOT]["n"], 5)
        self.assertEqual(len(seed_impact(report).splitlines()[3:]), 5 * 2 * 2 * 3)
        self.assertFalse(_cell(report)["timing_candidate"])
        for c in rows:
            if c["helper_load"] == 4:
                c["arms"]["pcp2"]["append_prompt_sha256"] = "other"
        report = _report(rows, lengths=(2048, 3072))
        self.assertEqual(_cell(report)["timing"][TPOT]["n"], 0)
        self.assertIn("no matched inputs", table(report))
        self.assertIn("no matched inputs", seed_impact(report))

    def test_merged_chunks_and_trajectory_changes(self):
        rows = _cases540()
        c = next(c for c in rows if c["helper_load"] == 1)
        r = c["arms"]["pcp1"]["helper_streams"][0]
        r.update(max_gap_ms=None, output_sha256="different")
        c["arms"]["pcp1"]["reuse_leaked"] = True
        cell = _cell(_report(rows))
        self.assertEqual(cell["helpers"]["max_gap_ms"]["n"], 5)
        self.assertEqual(cell["helpers"]["tpot_ms"]["n"], 6)
        self.assertEqual(cell["helpers"]["changed"], 1)
        self.assertTrue(cell["timing_candidate"])
        self.assertIn("reuse_excluded", cell["review_reasons"])
        c["arms"]["pcp1"]["correct"]["append"] = False
        self.assertFalse(_cell(_report(rows))["timing_candidate"])

    def test_gain_requires_seed_consistency(self):
        rows = _cases540()
        weak = [c for c in rows if c["helper_load"] == 1][:2]
        for i, c in enumerate(weak):
            for slot in ("pcp1", "pcp2"):
                timing = c["arms"][slot]["timing"]
                timing.update(append_ttft_ms=33, warm_plus_ttft_ms=37)
            cell = _cell(_report(rows))
            self.assertLess(cell["timing"]["append_ttft_ms"]["delta_ms"]["mean"], 0)
            self.assertEqual(cell["timing_candidate"], i == 0)

    def test_invalid_grid_or_evidence(self):
        rows = _cases540()
        with self.assertRaises(ValueError):
            _report(rows[1:])
        with self.assertRaises(ValueError):
            _report(rows, lengths=(2048, 4096))
        c = next(c for c in rows if c["helper_load"] == 4)
        for error in (dict(device=7), dict(index=1), dict(before=1), dict(tpot_ms=0), dict(max_gap_ms=-1)):
            log = c["arms"]["native1"]["helper_streams"]
            with self.subTest(error=error), self.assertRaises(ValueError):
                saved = log[0]
                log[0] = dict(saved, **error)
                _report(rows)
            log[0] = saved
        c["arms"]["audit"]["helper_streams"].pop()
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            _report(rows)


if __name__ == "__main__":
    unittest.main()
