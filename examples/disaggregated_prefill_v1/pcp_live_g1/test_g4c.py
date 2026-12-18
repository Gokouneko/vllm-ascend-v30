# SPDX-License-Identifier: Apache-2.0
"""Drive both fresh streams through real G4C client logging, online checks and offline reconstruction."""

from __future__ import annotations

import json
import unittest
from collections import Counter
from unittest.mock import patch

import launch_g4c
from analyze_g4c import FIELDS, _repeats, analyze, sensitivity
from g1_verify import LAYERS
from g4_plan import BACKGROUNDS, LENGTHS, SHAPES
from g4b_plan import OPS
from g4c_plan import PAIRS, STREAMS, geometry, layouts, trials
from g4c_verify import compact, verify
from g22_plan import trial_dir
from review_g4c import PEAK, REST, TPOT, review, summarize
from test_g2_verify import save
from test_g4 import AutoFixture, _records
from test_g4a import _receipts as trace_receipts
from test_g22_verify import read


def _receipts(folder, t, turns, decision):
    (trace_receipts if t["accuracy_only"] else _records)(folder, t, turns, decision)
    worker = read(folder / "worker.json")
    worker.update(append_arm=t["append_arm"], accuracy_only=t["accuracy_only"])
    if t["mode"] == "C":
        n, suffix = t["background"], t["suffix"]
        helper = read(folder / "helper.json")
        for side, record in (("D", worker), ("H", helper)):
            rows = geometry(side, n, suffix)
            local = suffix // 2 + (n if side == "D" else 0)
            probe = record.setdefault("projection_probe", dict(side=side, arm="L"))
            probe["padded"] = {op: [*rows[op], local, LAYERS] for op in (OPS if side == "H" else ("qkv",))}
            if side == "D":
                worker["row_plan"] = rows
                worker["g4"].update(mlp_rows=[[rows["mlp"][0]]] * LAYERS, o_rows=[rows["o"][0]] * LAYERS)
        # Introduce a difference only on the second input after the timing phase.
        if t["phase"] == "trace" and t["pair"] == 4 and t["cell"] == 0:
            worker["g4"]["append_state"]["h_v"][-1] = "b" * 64
        save(folder / "helper.json", helper)
    save(folder / "worker.json", worker)


class TestPlan(unittest.TestCase):
    def test_balanced_no_auto_and_no_mutable_profile(self):
        plan = dict(
            g3=True, g4c=True, lengths=list(LENGTHS), backgrounds=list(BACKGROUNDS), pairs=PAIRS, frozen_rows=layouts()
        )
        seq = trials(plan)
        self.assertEqual(len(seq), 156)
        self.assertEqual(seq[0]["mode"], "C")
        counts = Counter()
        for a, b in zip(seq[::2], seq[1::2]):
            self.assertEqual({a["mode"], b["mode"]}, {"B1", "C"})
            for k in ("cell", "phase", "pair", "g4c_stream"):
                self.assertEqual(a[k], b[k])
            counts[a["cell"], a["g4c_stream"], a["phase"], a["mode"]] += 1
        for i, _ in enumerate(SHAPES):
            for stream in STREAMS:
                for mode in ("B1", "C"):
                    self.assertEqual(counts[i, stream, "timing", mode], 2)
                    self.assertEqual(counts[i, stream, "trace", mode], 1)
        plan["frozen_rows"]["2048/8"]["D"]["qkv"][0] += 1
        with self.assertRaises(ValueError):
            trials(plan)


class TestSensitivity(unittest.TestCase):
    def test_balance_by_input_and_leave_one_pair_out(self):
        def pair(i, stream, first, change):
            return dict(pair=i, input=stream, first=first, delta_ms=dict.fromkeys(FIELDS, change))

        rows = [pair(1, 1, "B1", -3), pair(3, 1, "L", -1), pair(2, 2, "L", 1), pair(4, 2, "B1", 3)]
        result = sensitivity(rows + [pair(5, 1, "B1", -3)])
        self.assertEqual(result["order_balanced_ms"][TPOT], -0.5)
        self.assertEqual(result["input_order_balanced_ms"][TPOT], 0)
        self.assertEqual(result["by_input_ms"]["2"][TPOT], 2)
        self.assertEqual(result["leave_one_out_range_ms"][TPOT], [-1.5, 0])
        partial = sensitivity(rows[:-1])
        self.assertIsNone(partial["input_order_balanced_ms"])
        self.assertIsNone(partial["by_input_ms"]["2"])
        self.assertEqual(partial["unestimable_deletions"], [1])
        self.assertIsNone(sensitivity(rows[:1])["order_balanced_ms"])
        self.assertIsNone(sensitivity([])["leave_one_out_range_ms"][TPOT])

    def test_repetition_requires_matching_input_output_and_opposite_position(self):
        plan = {
            ("trace", pair, arm): dict(index=i, g4c_stream=1)
            for i, (pair, arm) in enumerate(((1, "B1"), (1, "L"), (3, "L"), (3, "B1")))
        }
        controls = {
            arm: dict(eligible=1, observations=[dict(trial=trial, output="opposite", mixed_position=34)])
            for arm, trial in (("B1", 3), ("L", 2))
        }
        event = dict(
            phase="trace",
            pair=1,
            trials=[0, 1],
            g4c_stream=1,
            same_input=True,
            controls=controls,
            mixed_positions=[[33], [34]],
        )
        self.assertEqual(_repeats(event, plan), {"B1": [3], "L": []})
        controls["B1"]["observations"][0]["output"] = "own"
        self.assertEqual(_repeats(event, plan), {"B1": [], "L": []})
        controls["B1"]["observations"][0]["trial"] = 2
        with self.assertRaisesRegex(ValueError, "same-arm"):
            _repeats(event, plan)


class TestG4C(AutoFixture):
    expected_status = "G4C_REVIEW"

    def _check_diagnosis(self, out):
        short = review(out / "summary.json")
        full = review(out)
        stats = analyze(full)
        self.assertEqual(stats["status"], "G4C_REVIEW")
        self.assertEqual(stats["overall"]["pairs"], 48)
        for cell in stats["cells"]:
            self.assertEqual(cell["counts_b1_first_l_first"], {"1": [2, 2], "2": [2, 2]})
            self.assertEqual(cell["input_order_balanced_ms"][TPOT], cell["order_balanced_ms"][TPOT])
        with self.assertRaisesRegex(ValueError, "full run directory"):
            analyze(short)
        pair = full["cells"][0]["details"]["valid_pairs"][0]
        pair["trials"].reverse()
        with self.assertRaisesRegex(ValueError, "timing pair order"):
            analyze(full)
        pair["trials"].reverse()
        self.assertEqual(full.pop("source"), "run_directory")
        self.assertEqual(short.pop("source"), "summary")
        self.assertEqual(short["cells"][0]["verdict"]["inputs"]["2"]["status"], "REVIEW")
        self.assertFalse(short["cells"][0]["verdict"]["inputs"]["2"]["append_complete"])
        for key in ("prompt_ids", "output_ids", "sha256"):
            self.assertNotIn(key, json.dumps(full))
        for cell in full["cells"]:
            data = cell.pop("details")
            self.assertEqual(set(data["events"]), {"trace", "timing", "warmup"})
            self.assertEqual([data["by_first"][k]["count"] for k in ("B1", "L")], [4, 4])
            self.assertEqual(len(data["valid_pairs"]), PAIRS)
            for pair in data["valid_pairs"]:
                delta = pair["delta_ms"]
                self.assertAlmostEqual(delta[TPOT], delta[PEAK] + delta[REST], delta=2e-6)
                self.assertAlmostEqual(
                    delta["append_ttft_ms"],
                    delta["send_to_mix_ms"] + delta["d_mixed_ms"] + delta["mix_end_to_first_ms"],
                    delta=2e-6,
                )
                self.assertEqual(set(pair["l_wait_ms"]), {"d", "h"})
        self.assertEqual(json.loads(json.dumps(full)), short)
        bad = read(out / "summary.json")
        bad["cells"][0]["timing"]["metrics"][PEAK][bad["metric_columns"].index("balanced_mean_ms")] += 1
        with self.assertRaisesRegex(ValueError, "Non-additive"):
            summarize(bad)
        missing = read(out / "summary.json")
        del missing["cells"][0]["timing"]["by_stream"]["2"]
        with self.assertRaisesRegex(ValueError, "Missing timing input"):
            summarize(missing)

    def test_review_reconstruction_and_contamination_checks(self):
        with patch("test_g4._records", _receipts):
            out, report = self.run_review(launch_g4c.main, None)
        self.assertEqual(report["pairs"], dict(trace=24, warmup=6, timing=48))
        self.assertEqual((report["link"]["calls"], report["link"]["splits"]), (4553, 78))
        self.assertEqual(report["totals"]["append_matched"], 23)
        self.assertEqual(report["totals"]["timed_valid"], 48)
        self.assertEqual(report["totals"]["decode_matched"], 288)
        self.assertEqual(report["totals"]["timing_outcomes"], {"lower_in_both_orders": 4, "tpot_regression": 2})
        self.assertNotIn([4096, 16], report["totals"]["fully_checked_wins"])
        self.assertEqual(len(report["totals"]["fully_checked_wins"]), 3)
        digest = read(out / "summary.json")
        self.assertEqual(digest, compact(report))
        self._check_diagnosis(out)
        self.assertLess((out / "summary.json").stat().st_size, 46000)
        first = digest["cells"][0]["inputs"]
        self.assertTrue(first["1"]["append"]["complete_match"])
        self.assertEqual(first["2"]["append"]["paired"]["differences"][0]["first_kv_layer"], {"h_v": 27})
        self.assertEqual(report, json.loads(json.dumps(verify(out))))
        t = next(t for t in self.sequence if t["mode"] == "C" and t["phase"] == "timing")
        for rank, field in (("worker", "hidden"), ("helper", "stages"), ("helper", "offset")):
            path = trial_dir(self.root, t) / f"{rank}.json"
            original, modified = read(path), read(path)
            if field == "hidden":
                modified["g4"]["hidden"] = []
            elif field == "stages":
                modified["projection_probe"]["stages"] = {}
            else:
                modified["projection_probe"]["padded"]["mlp"][1] += 1
            save(path, modified)
            self.assertEqual(verify(out)["status"], "G4C_FAIL")
            save(path, original)
