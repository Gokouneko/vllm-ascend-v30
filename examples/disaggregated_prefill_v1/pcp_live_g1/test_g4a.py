# SPDX-License-Identifier: Apache-2.0
"""Drive the complete G4A launcher and its standalone verifier without accelerator hardware."""

from __future__ import annotations

import json
import unittest
from unittest.mock import patch

import launch_g4a
from g1_verify import LAYERS
from g4_plan import BACKGROUNDS, LENGTHS, SHAPES
from g4a_plan import GROUPS, arms, trials
from g4a_verify import verify
from g4r_append import KV
from g22_plan import trial_dir
from test_g2_verify import save
from test_g4 import AutoFixture, _records
from test_g22_verify import read


def _probe(t, side):
    label, n, u = t["append_arm"], t["background"], t["suffix"]
    offset = n + u // 2 if side == "H" else 0
    row = [n + u, offset, u // 2 if side == "H" else n + u // 2, LAYERS]
    padded = {"qkv": row} if label in ("Q", "F") else {}
    if side == "H" and label == "F":
        padded.update(o=row, mlp=row)
    keys = ("qkv_in", "qkv_out", "o_in", "o_out", "mlp_in", "mlp_out", "next_qkv_in", "next_qkv_out")
    stages = {s: dict.fromkeys(keys, "a" * 64) for s in (("D", "H") if side == "B1" else (side,))}
    if label == "R":
        stages[side]["qkv_out" if u == 2048 else "o_out"] = "e" * 64
    if label == "Q" and side == "H":
        stages[side]["o_out"] = "e" * 64
    return dict(arm=label, side=side, padded=padded, stages=stages)


def _receipts(folder, t, turns, decision):
    _records(folder, t, turns, decision)
    label = t["append_arm"]
    worker = read(folder / "worker.json")
    data = worker["g4"]
    worker.update(append_arm=label, accuracy_only=True, projection_probe=_probe(t, "B1" if label == "B1" else "D"))
    state = {k: ["a" * 64] * LAYERS for k in KV}
    state["last_hidden"] = "a" * 64
    if label == "B1":
        data["replay"]["repeat_o"][0][0] = "a" * 64
    else:
        helper = read(folder / "helper.json")
        helper["projection_probe"] = _probe(t, "H")
        save(folder / "helper.json", helper)
        if label == "R":
            for k in KV:
                state[k][0 if t["suffix"] == 2048 and k != "h_v" else 1] = "b" * 64
            state["last_hidden"] = "c" * 64
        if label == "Q":
            state["h_v"][1] = "b" * 64
    data["append_state"] = state
    save(folder / "worker.json", worker)


class TestPlan(unittest.TestCase):
    def test_balanced_trace_only(self):
        plan = dict(
            g3=True, g4a=True, accuracy_only=True, lengths=list(LENGTHS), backgrounds=list(BACKGROUNDS), pairs=GROUPS
        )
        sequence = trials(plan)
        self.assertEqual(len(sequence), 40)
        self.assertEqual(sequence[0]["mode"], "C")
        self.assertEqual(sum(t["mode"] == "C" for t in sequence), 28)
        for i, (s, n) in enumerate(SHAPES):
            order = arms(s)
            self.assertEqual(tuple(t["append_arm"] for t in sequence if t["cell"] == i), order + order[::-1])
        for bad in (dict(g4r=True), dict(accuracy_only=False), dict(pairs=1)):
            with self.assertRaises(ValueError):
                trials({**plan, **bad})


class TestG4A(AutoFixture):
    expected_status = "G4A_REVIEW"

    def test_launch_verify_and_detect_changed_receipts(self):
        with patch("test_g4._records", _receipts):
            out, r = self.run_review(launch_g4a.main, None)
        self.assertTrue(r["accuracy_only"])
        self.assertEqual((r["trials_completed"], r["runner_order_trials"]), (40, 40))
        self.assertEqual((r["link"]["calls"], r["link"]["splits"]), (29 + 28 * 58, 28))
        self.assertEqual(r["by_arm"]["F"]["append_matched"], 12)
        self.assertEqual(r["by_arm"]["F"]["shapes_ok"], 6)
        self.assertEqual(r["by_arm"]["R"]["append_matched"], 0)
        self.assertEqual(r["by_arm"]["Q"]["pairs"], 4)
        self.assertFalse((self.root / "profile.json").exists())
        for cell in r["cells"]:
            rows = cell["comparisons"]
            self.assertEqual(rows["F"]["review_reasons"], [])
            self.assertTrue(rows["F"]["projections"]["complete_match"])
            self.assertFalse(rows["R"]["projections"]["complete_match"])
            self.assertEqual(rows["F"]["trace"]["position_review"]["routes"], {"B1-F": 2})
            self.assertIn("append_state", rows["R"]["review_reasons"])
            self.assertEqual("Q" in rows, cell["suffix"] == 2048)
        self.assertNotIn("e" * 64, json.dumps(r["cells"]))
        self.assertNotIn("metrics", json.dumps(r))
        self.assertEqual(json.loads(json.dumps(verify(out))), r)
        folder = trial_dir(self.root, next(t for t in self.sequence if t["append_arm"] == "F"))
        for filename in ("worker.json", "helper.json"):
            path = folder / filename
            original = read(path)
            broken = read(path)
            broken["projection_probe"]["padded"]["qkv"][1] += 1
            save(path, broken)
            self.assertEqual(verify(out)["status"], "G4A_FAIL")
            save(path, original)
        record = read(folder / "worker.json")
        record["append_arm"] = "R"
        save(folder / "worker.json", record)
        self.assertEqual(verify(out)["status"], "G4A_FAIL")
