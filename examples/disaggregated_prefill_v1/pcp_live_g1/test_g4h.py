# SPDX-License-Identifier: Apache-2.0
"""Exercise G4H request-based dispatch, paired timing and evidence checks with synthetic service records."""

from __future__ import annotations

import asyncio
import json
import unittest
from functools import partial
from types import SimpleNamespace as NS

import g4h_runtime
import g4h_verify
import launch_g4h
import review_g4h
from g1_verify import digest
from g4_runtime import ticket
from g22_plan import trial_dir
from test_g2_verify import save
from test_g4 import AutoFixture, _capture
from test_g4f import _receipts
from test_g22_verify import make_trial, read


class TestDispatch(unittest.TestCase):
    def test_observed_step_only(self):
        worker = NS(_trial={"g4f_arm": "A", "background": 16}, _g2_channel=object())
        output = NS(num_scheduled_tokens={"x": 4096})
        request = NS(req_id="x", num_computed_tokens=8192)
        cfg = NS(prefix=8192, half=2048, block=128)
        for n, expected in ((8, "candidate"), (16, "other_load"), (7, "unsupported_layout")):
            with self.subTest(n=n):
                decision = g4h_runtime.select(worker, output, request, range(n), cfg)
                self.assertEqual(decision["reason"], expected)
                self.assertEqual(decision["mode"], "C" if n == 8 else "B1")
        worker._g2_channel = None
        self.assertEqual(g4h_runtime.select(worker, output, request, range(8), cfg)["mode"], "B1")


def _changed(t, mode, folder, config):
    turns = _capture(t, mode, folder, config)
    if (t["g4f_arm"], t["cell"], t["pair"]) == ("A", 0, 1):
        row = turns["bg"][0]
        row["output_ids"][68] += 1
        row["output_sha256"] = digest(row["output_ids"])
    return turns


class G4HFixture(AutoFixture):
    capture = staticmethod(_changed)

    async def _benchmark(self, args, mode, folder, **kw):
        t = read(self.root / "current.json")
        decision = None
        if mode == "AUTO":
            decision = g4h_runtime.decide(
                t["g4f_arm"], prefix=8192, suffix=t["suffix"], decodes=t["background"], block=128, ready=True
            )
            mode = decision["mode"]
        self.last = await asyncio.to_thread(
            make_trial,
            self.root,
            dict(vars(args), model=str(args.model)),
            self.plan,
            t,
            capture=partial(self.capture, t, mode),
        )
        trial = dict(t, mode=mode, append_arm="E" if mode == "C" else "B1")
        _receipts(folder, trial, self.last, decision)
        if decision:
            worker = read(folder / "worker.json")
            worker["g4h"] = True
            save(folder / "worker.json", worker)
            save(folder / "entry.json", worker)
            if mode == "C":
                save(folder / "accepted.json", ticket(worker))
        return self.last


class TestG4H(G4HFixture):
    expected_status = "G4H_REVIEW"

    def test_recompute_decisions_windows_and_never_repair_an_exclusion(self):
        out, report = self.run_review(launch_g4h.main, None)
        self.assertEqual(report["trials_completed"], 204)
        self.assertEqual((report["link"]["calls"], report["link"]["splits"]), (3973, 68))
        self.assertEqual(report["groups"], {"warmup": 3, "timing": 48})
        self.assertEqual(report["totals"]["B1_vs_A"]["valid"], 47)
        self.assertEqual(report["totals"]["B1_vs_E"]["valid"], 48)
        for cell in report["cells"]:
            active = cell["cell"] == 0
            self.assertEqual(cell["routes"]["A"]["modes"], {"C" if active else "B1": 16})
            self.assertEqual(cell["routes"]["E"]["modes"], {"C": 16})
            self.assertEqual(cell["events"]["native_agree"]["A"]["same_position_late"], int(active))
            auto = cell["auto_windows"]["native_mean_vs_A"]
            self.assertEqual(auto["matched"]["groups"], 15 if active else 16)
            self.assertEqual(auto["all"]["adjusted_8gap"]["mean_ms"], -20 if active else 0)
            self.assertEqual([x["groups"] for x in auto["by_e_slot"]], [4] * 4)
        self.assertEqual(read(out / "summary.json"), g4h_verify.compact(report))
        self.assertEqual(report, json.loads(json.dumps(g4h_verify.verify(out))))
        review = review_g4h.review(out)
        self.assertEqual(review["status"], "G4H_REVIEW", review)
        self.assertTrue(review["summary_verified"])
        self.assertEqual(review["changed_streams"], 1)
        case = review["cases"][0]
        self.assertEqual((case["arm"], case["mode"], case["streams"][0]["first_output"]), ("A", "C", 68))
        for cell, file in ((0, "accepted"), (1, "entry")):
            trial = next(t for t in self.sequence if t["cell"] == cell and t["g4f_arm"] == "A")
            path = trial_dir(self.root, trial) / f"{file}.json"
            original = read(path)
            save(path, dict(original, decision={}))
            self.assertEqual(g4h_verify.verify(out)["status"], "G4H_FAIL")
            save(path, original)
