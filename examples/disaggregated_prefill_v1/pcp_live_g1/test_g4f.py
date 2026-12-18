# SPDX-License-Identifier: Apache-2.0
"""Exercise the six-arm G4F timing sweep, including a divergent U output and offline audit."""

from __future__ import annotations

import json
import unittest
from collections import Counter
from itertools import combinations
from unittest.mock import patch

import g4c_plan
import g4g_verify
import launch_g4f
from g1_verify import LAYERS, digest
from g4b_plan import OPS
from g4f_plan import ARMS, BACKGROUNDS, LENGTHS, PAIRS, SHAPES, STREAMS, geometry, layouts, selected, trials
from g4f_verify import compact, verify
from g22_plan import trial_dir
from test_g2_verify import save
from test_g4 import AutoFixture, _capture, _records
from test_g22_verify import read


def _branch(trial, mode, folder, config):
    turns = _capture(trial, mode, folder, config)
    if (trial["cell"], trial["pair"], trial["g4f_arm"]) == (0, 1, "U"):
        # Change one output after the verified mixed position, preserving all pre-append inputs.
        row = turns["bg"][1]
        row["output_ids"][68] += 1
        row["output_sha256"] = digest(row["output_ids"])
    return turns


def _receipts(folder, trial, turns, decision):
    _records(folder, trial, turns, decision)
    worker = read(folder / "worker.json")
    n, suffix, arm = trial["background"], trial["suffix"], trial["append_arm"]
    worker.update(g4f=True, g4f_arm=trial["g4f_arm"], append_arm=arm, accuracy_only=False)
    if trial["mode"] == "C":
        helper = read(folder / "helper.json")
        for side, record in (("D", worker), ("H", helper)):
            rows = geometry(side, n, suffix, arm)
            local = suffix // 2 + (n if side == "D" else 0)
            padded = {op: [*rows[op], local, LAYERS] for op in (OPS if side == "H" else ("qkv",))}
            probe = dict(side=side, arm=arm, padded=padded)
            if arm == "E":
                layout = selected(side, n, suffix)
                counts = {op: [[block[1] for block in blocks]] * LAYERS for op, blocks in layout.items()}
                probe["mlp_probe"] = dict(selected=layout, counts=counts)
            record["projection_probe"] = probe
            if side == "D":
                worker["row_plan"] = rows
                worker["g4"].update(mlp_rows=[[rows["mlp"][0]]] * LAYERS, o_rows=[rows["o"][0]] * LAYERS)
        save(folder / "helper.json", helper)
    save(folder / "worker.json", worker)


class TestPlan(unittest.TestCase):
    def test_balance_each_input_and_compare_only_within_groups(self):
        plan = dict(
            g3=True,
            g4f=True,
            lengths=list(LENGTHS),
            backgrounds=list(BACKGROUNDS),
            pairs=PAIRS,
            frozen_rows=g4c_plan.layouts(),
            e_layouts=layouts(),
        )
        seq = trials(plan)
        self.assertEqual(len(seq), 324)
        self.assertEqual(seq[0]["mode"], "C")
        self.assertEqual([t["index"] for t in seq], list(range(len(seq))))
        counts = Counter()
        groups = set()
        for start in range(0, len(seq), len(ARMS)):
            block = seq[start : start + len(ARMS)]
            cell, pair, stream = (block[0][key] for key in ("cell", "pair", "g4c_stream"))
            self.assertNotIn((cell, pair), groups)
            groups.add((cell, pair))
            labels = [t["g4f_arm"] for t in block]
            self.assertCountEqual(labels, ("B1", "R", "L", "E", "H0", "U"))
            for t in block:
                self.assertEqual((t["cell"], t["pair"], t["g4c_stream"]), (cell, pair, stream))
                self.assertEqual((t["suffix"], t["background"]), SHAPES[cell])
                self.assertEqual(t["phase"], "timing" if pair else "warmup")
                self.assertFalse(t["accuracy_only"])
                label = t["g4f_arm"]
                native = label in ("B1", "R")
                self.assertEqual(t["append_arm"], "B1" if native else label)
                self.assertEqual(t["mode"], "B1" if native else "C")
            if pair:
                for left, right in combinations(labels, 2):
                    counts[cell, stream, left, right] += 1
        self.assertEqual(groups, {(cell, pair) for cell in range(len(SHAPES)) for pair in range(PAIRS + 1)})
        for cell in range(len(SHAPES)):
            for stream in STREAMS:
                for left, right in combinations(ARMS, 2):
                    self.assertEqual(counts[cell, stream, left, right], 2)
                    self.assertEqual(counts[cell, stream, right, left], 2)
        plan["e_layouts"]["2048/8"]["H"]["gate_up"][0][1] += 1
        with self.assertRaises(ValueError):
            trials(plan)

    def test_frozen_mlp_layouts_match_g4e_run_one(self):
        for suffix, n in SHAPES:
            for side in ("D", "H"):
                local = suffix // 2 + (n if side == "D" else 0)
                if suffix == 2048:
                    gate = [[local - 512, 640, 0], [512, 640, 0]]
                elif suffix == 3072:
                    gate = [[local, 2304 + n, 0]]
                else:
                    gate = [[local, 4096 + n, 0 if side == "D" else 2048 + n]]
                self.assertEqual(selected(side, n, suffix), dict(gate_up=gate, down=[[local, local, 0]]))
                baseline = geometry(side, n, suffix, "L")
                no_padding = {name: [local, 0] for name in OPS}
                self.assertEqual(geometry(side, n, suffix, "E"), dict(baseline, mlp=[local, 0]))
                self.assertEqual(geometry(side, n, suffix, "H0"), baseline if side == "D" else no_padding)
                self.assertEqual(geometry(side, n, suffix, "U"), no_padding)


class TestG4F(AutoFixture):
    expected_status = "G4F_REVIEW"

    def test_sweep_reconstruction_and_divergent_output(self):
        with patch("test_g4._capture", _branch), patch("test_g4._records", _receipts):
            out, report = self.run_review(launch_g4f.main, None)
        self.assertEqual(report["trials_completed"], 324)
        self.assertEqual((report["link"]["calls"], report["link"]["splits"]), (12557, 216))
        unpadded = report["totals"]["B1_vs_U"]
        self.assertEqual((unpadded["planned"], unpadded["valid"]), (48, 47))
        self.assertEqual(unpadded["dropped"], {"background_changed": 1})
        self.assertEqual(unpadded["background_output_changes"], 1)
        first = report["cells"][0]
        self.assertEqual(first["status"], "REVIEW")
        self.assertTrue(all(c["status"] == "OK" for c in report["cells"][1:]))
        contrast = first["contrasts"]["B1_vs_U"]
        self.assertEqual(contrast["all"]["pairs"], PAIRS)
        self.assertEqual(contrast["matched"]["pairs"], PAIRS - 1)
        (event,) = contrast["rows"][0]["events"]
        self.assertEqual((event["turn"], event["stream"], event["first_output"]), ("bg", 1, 68))
        self.assertEqual(event["vs_mixed"], ["after", "after"])
        self.assertEqual(event["received_before_send"], [False, False])
        self.assertEqual(report["totals"]["H0_vs_U"]["valid"], 47)
        for cell in report["cells"]:
            for name in ("B1_vs_R", "B1_vs_E"):
                for cohort in ("all", "matched"):
                    row = cell["contrasts"][name][cohort]
                    self.assertEqual(row["pairs"], PAIRS)
                    expected = 0 if name == "B1_vs_R" else 10 if cell["suffix"] == 2048 else -20
                    self.assertAlmostEqual(row["input_order_balanced_ms"]["d_mixed_ms"], expected)
        digest = read(out / "summary.json")
        self.assertEqual(digest, compact(report))
        for cell in digest["cells"]:
            samples = [dict(zip(digest["sample_fields"], row)) for row in cell["samples"]]
            self.assertEqual(len(samples), PAIRS * len(ARMS))
            self.assertEqual({r["pair"] for r in samples}, set(range(1, PAIRS + 1)))
            for r in samples:
                self.assertGreater(r["bg_tpot_mean_ms"], 0)
                self.assertEqual(r["d_exchange_ms"] is None, r["arm"] in ("B1", "R"))
        self.assertEqual(digest["cells"][0]["contrasts"]["B1_vs_U"]["exclusions"][0]["events"], [event])
        self.assertEqual(report, json.loads(json.dumps(verify(out))))
        review = g4g_verify.compact(g4g_verify.verify(out, g4f=True))
        for cell in review["cells"]:
            windows = cell.pop("windows")
            events = cell.pop("events")
            self.assertEqual(events["B1_vs_E"]["streams"], cell["background"] * PAIRS)
            self.assertEqual(windows["native_mean_vs_E"]["all"]["groups"], PAIRS)
        self.assertEqual(json.loads(json.dumps(review)), digest)
        trial = next(t for t in self.sequence if t["g4f_arm"] == "E")
        for rank, field in (("worker", "counts"), ("helper", "selected"), ("helper", "first_bad")):
            path = trial_dir(self.root, trial) / f"{rank}.json"
            original, altered = read(path), read(path)
            inner = altered["projection_probe"]["mlp_probe"]
            if field == "first_bad":
                inner[field] = {}
            else:
                inner[field]["gate_up"][0][0] += 1
            save(path, altered)
            self.assertEqual(verify(out)["status"], "G4F_FAIL")
            save(path, original)
