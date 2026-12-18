# SPDX-License-Identifier: Apache-2.0
"""Drive the whole G4D launcher with real input generation and small CPU tensors."""

from __future__ import annotations

import json
import unittest
from functools import partial
from unittest.mock import patch

import launch_g4d
import torch
from g1_verify import LAYERS
from g4_plan import BACKGROUNDS, LENGTHS, SHAPES
from g4b_plan import OPS
from g4c_plan import layouts
from g4d_capture import persist
from g4d_numeric import compare
from g4d_plan import ARMS, GROUPS, geometry, trials
from g4d_verify import compact, verify
from g22_plan import trial_dir
from test_g2_verify import save
from test_g4 import AutoFixture
from test_g4a import _receipts as trace_receipts
from test_g22_verify import read


def _receipts(folder, t, turns, decision):
    trace_receipts(folder, t, turns, decision)
    n, suffix, arm = t["background"], t["suffix"], t["append_arm"]
    worker = read(folder / "worker.json")
    worker["g4d"] = True
    store = folder.parents[1] / "g4d-values"
    slots = torch.ones(suffix // 2, dtype=torch.bfloat16)
    same = persist(store, slots)
    state = {k: [same] * LAYERS for k in ("d_k", "h_k", "d_v", "h_v")}
    state["last_hidden"] = persist(store, torch.ones(2, dtype=torch.bfloat16))
    logits = torch.zeros(worker["vocab_size"])
    logits[worker["top1"][-1]] = 2
    if arm == "L" and t["cell"] == 0 and t["pair"] == 4:
        logits[-1] = 1
    worker["append_logits_sha256"] = persist(store, logits, logits=True)
    if arm != "B1":
        helper = read(folder / "helper.json")
        for side, record in (("D", worker), ("H", helper)):
            rows = geometry(side, n, suffix, arm)
            local = suffix // 2 + (n if side == "D" else 0)
            record["projection_probe"]["padded"] = {
                op: [*rows[op], local, LAYERS] for op in (OPS if side == "H" else ("qkv",))
            }
            if side == "D":
                worker["row_plan"] = rows
                worker["g4"].update(o_rows=[rows["o"][0]] * LAYERS, mlp_rows=[[rows["mlp"][0]]] * LAYERS)
        if arm in ("H0", "U"):
            slots[-1] = 2
            state["h_k"][3] = persist(store, slots)
        if arm == "U":
            worker["g4"]["hidden"][0] = "e" * 64
        save(folder / "helper.json", helper)
    worker["g4"]["append_state"] = state
    save(folder / "worker.json", worker)


class TestPlan(unittest.TestCase):
    def test_separate_reversed_groups(self):
        plan = dict(
            g3=True,
            g4d=True,
            accuracy_only=True,
            pairs=GROUPS,
            lengths=list(LENGTHS),
            backgrounds=list(BACKGROUNDS),
            frozen_rows=layouts(),
        )
        seq = trials(plan)
        self.assertEqual(len(seq), 96)
        for cell in range(len(SHAPES)):
            for stream in (1, 2):
                rows = [t for t in seq if t["cell"] == cell and t["g4c_stream"] == stream]
                names = [r["append_arm"] for r in rows]
                self.assertEqual(set(names[:4]), set(ARMS))
                self.assertEqual(names[:4], names[:3:-1])
                self.assertEqual(len({r["pair"] for r in rows}), 2)
        plan["frozen_rows"]["2048/8"]["D"]["mlp"][0] += 1
        with self.assertRaises(ValueError):
            trials(plan)


class TestG4D(AutoFixture):
    expected_status = "G4D_REVIEW"

    def check_checkpoint(self, cells, checkpoint):
        # Raw values are read only after shutdown. All live evidence must already be present.
        self.assertEqual(len(checkpoint), len(cells))
        for cell, before in zip(cells, checkpoint):
            self.assertEqual(before["status"], "PENDING_NUMERIC")
            for key, data in cell["inputs"].items():
                old = before["inputs"][key]
                self.assertEqual(old["direct_decode"], data["direct_decode"])
                self.assertEqual(old["trials"], data["trials"])
                for arm, check in data["comparisons"].items():
                    self.assertNotIn("numbers", old["comparisons"][arm])
                    for field in ("append", "trace", "projections"):
                        self.assertEqual(check[field], old["comparisons"][arm][field])

    def test_separate_drift_from_background_and_replay(self):
        tiny = partial(compare, heads=1, dim=1, hidden=2)
        with patch("test_g4._records", _receipts), patch("g4d_numeric.compare", tiny):
            out, report = self.run_review(launch_g4d.main, None)
            self.assertEqual((report["link"]["calls"], report["link"]["splits"]), (4205, 72))
            totals = report["totals"]
            self.assertEqual(totals["L"]["logits_changed"], 1)
            self.assertEqual(totals["H0"]["h_kv_changed"], 24)
            self.assertEqual(totals["H0"]["decode"]["changed"], 0)
            self.assertEqual(totals["U"]["decode"]["state_changed"], 24)
            data = report["cells"][0]["inputs"]["2"]
            self.assertEqual(data["direct_decode"]["H0_vs_U"]["state_changed"], 2)
            self.assertEqual(data["comparisons"]["L"]["status"], "REVIEW")
            self.assertIn("L_logits_repeat", data["comparisons"]["L"]["review_reasons"])
            self.assertEqual(read(out / "summary.json"), compact(report))
            self.assertEqual(report, json.loads(json.dumps(verify(out))))
            t = next(t for t in self.sequence if t["append_arm"] == "H0")
            path = trial_dir(self.root, t) / "helper.json"
            helper = read(path)
            helper["projection_probe"]["padded"]["mlp"][0] += 16
            save(path, helper)
            self.assertEqual(verify(out)["status"], "G4D_FAIL")
