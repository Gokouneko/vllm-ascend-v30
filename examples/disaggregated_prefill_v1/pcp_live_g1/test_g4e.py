# SPDX-License-Identifier: Apache-2.0
"""Exercise the real G4E sweep with offline reconstruction, independent of the NPU."""

from __future__ import annotations

import json
import unittest
from functools import partial
from unittest.mock import patch

import launch_g4e
import test_g4d
from g1_verify import LAYERS
from g4c_plan import layouts
from g4d_numeric import compare
from g4d_verify import compact
from g4e_plan import ARMS, BACKGROUNDS, GROUPS, LENGTHS, OPS, SHAPES, candidates, choose, geometry, trials
from g4e_verify import verify
from g22_plan import trial_dir
from test_g2_verify import save
from test_g4 import AutoFixture
from test_g4d import _receipts as numeric_receipts
from test_g22_verify import read


def _receipts(folder, t, turns, decision):
    with patch("test_g4d.geometry", geometry):
        numeric_receipts(folder, t, turns, decision)
    n, suffix, arm = t["background"], t["suffix"], t["append_arm"]
    for side in ("D",) if arm == "B1" else ("D", "H"):
        path = folder / ("worker.json" if side == "D" else "helper.json")
        record = read(path)
        if side == "D":
            del record["g4d"]
            record.update(g4e=True, scan_index=t["scan_index"])
        if t["index"] == t["scan_index"] or arm == "E":
            grid = candidates(side, n, suffix)
            bad = {op: [None] * len(grid) for op in OPS}
            bad["gate_up"][0] = 1
            if t["cell"] == 1:
                bad["down"][-1] = 27
            if arm == "E":
                selection = choose(side, n, suffix, bad)["selected"]
                data = dict(selected=selection)
            else:
                selection = dict.fromkeys(OPS, grid[-1])
                data = dict(first_bad=bad)
            data["counts"] = {op: [[b[1] for b in selection[op]]] * LAYERS for op in OPS}
            record["projection_probe"]["mlp_probe"] = data
        save(path, record)


class TestPlan(unittest.TestCase):
    def test_schedule_and_shapes(self):
        plan = dict(
            g3=True,
            g4e=True,
            accuracy_only=True,
            frozen_rows=layouts(),
            lengths=list(LENGTHS),
            backgrounds=list(BACKGROUNDS),
            pairs=GROUPS,
        )
        sequence = trials(plan)
        self.assertEqual(len(sequence), 72)
        for cell, (suffix, n) in enumerate(SHAPES):
            rows = [t for t in sequence if t["cell"] == cell]
            self.assertEqual({t["scan_index"] for t in rows}, {rows[0]["index"]})
            self.assertEqual((rows[0]["append_arm"], rows[0]["g4c_stream"]), ("L", 1))
            for stream in (1, 2):
                labels = [t["append_arm"] for t in rows if t["g4c_stream"] == stream]
                self.assertEqual(set(labels[:3]), set(ARMS))
                self.assertEqual(labels[:3], labels[:2:-1])
            for side in ("D", "H"):
                grid = candidates(side, n, suffix)
                rows = geometry(side, n, suffix, "E")["mlp"][0]
                self.assertEqual(grid[-1], [[rows, *geometry(side, n, suffix, "L")["mlp"]]])
                costs = []
                for item in grid:
                    self.assertEqual(sum(b[0] for b in item), rows)
                    self.assertTrue(all(0 < b[0] <= b[1] and 0 <= b[2] <= b[1] - b[0] for b in item))
                    costs.append((sum(b[1] for b in item), len(item)))
                self.assertEqual(costs, sorted(costs))
                self.assertEqual(costs[:2], [(rows, 1), (rows, 2)])
                bad = {op: [0] * (len(grid) - 1) + [None] for op in OPS}
                self.assertEqual(choose(side, n, suffix, bad)["saved_rows"], dict.fromkeys(OPS, 0))
                bad["gate_up"][0] = True
                with self.assertRaises(ValueError):
                    choose(side, n, suffix, bad)
        plan["g4d"] = True
        with self.assertRaises(ValueError):
            trials(plan)


class TestG4E(AutoFixture):
    expected_status = "G4E_REVIEW"
    check_checkpoint = test_g4d.TestG4D.check_checkpoint

    def test_full_sweep_and_reject_drift(self):
        tiny = partial(compare, heads=1, dim=1, hidden=2)
        with patch("test_g4._records", _receipts), patch("g4d_numeric.compare", tiny):
            out, report = self.run_review(launch_g4e.main, None)
            self.assertEqual((report["link"]["calls"], report["link"]["splits"]), (2813, 48))
            self.assertEqual(report["totals"]["E"]["decode"]["aligned"], 288)
            self.assertEqual(report["totals"]["E"]["append_state_and_output_matched"], 24)
            self.assertEqual(report["totals"]["L"]["logits_changed"], 1)
            self.assertEqual(report["cells"][0]["inputs"]["2"]["direct_decode"]["L_vs_E"]["changed"], 0)
            self.assertEqual(report["cells"][1]["review_reasons"], ["unstable_L_replay", "no_row_savings"])
            self.assertEqual(report["cells"][1]["status"], "REVIEW")
            self.assertEqual(report["cells"][2]["status"], "OK")
            self.assertEqual(read(out / "summary.json"), compact(report))
            self.assertEqual(json.loads(json.dumps(verify(out))), report)
            trial = next(t for t in self.sequence if t["append_arm"] == "E")
            for rank, key in (("worker", "counts"), ("helper", "selected")):
                path = trial_dir(self.root, trial) / f"{rank}.json"
                original, altered = read(path), read(path)
                altered["projection_probe"]["mlp_probe"][key]["down"][0][0] += 1
                save(path, altered)
                self.assertEqual(verify(out)["status"], "G4E_FAIL")
                save(path, original)
