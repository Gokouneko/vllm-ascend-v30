# SPDX-License-Identifier: Apache-2.0
"""Drive calibration, route selection, a held-out slowdown and offline replay without an NPU."""

from __future__ import annotations

import asyncio
import unittest
from functools import partial

import launch_g4
from g1_verify import LAYERS
from g4_metrics import _stat, validate
from g4_runtime import policy, ticket
from g4_verify import verify
from g22_plan import trial_dir
from g32_plan import FOCUS
from g34_plan import STAGES, heights
from test_g2_verify import save
from test_g3_sizes import capture_arm
from test_g3_verify import FourArmFixture
from test_g22_verify import make_trial, read


def good_row():
    return dict(
        aligned=24,
        focus_checked=True,
        unsafe=False,
        pairs=4,
        by_order={k: [-1.0, -1.0] for k in (*policy.BENEFITS, policy.TPOT)},
    )


class TestAdmission(unittest.TestCase):
    def test_one_large_gain_does_not_hide_an_order_reversal(self):
        values = [(40, 39, True), (40, 41, False), (40, 37, True)]
        row, centers = _stat(values)
        self.assertEqual(centers, [-2, 1])
        self.assertEqual(row[-1], -0.5)
        pairs = [({}, {"summary": {"decision": {"mode": "C", "reason": "admit"}, "admission_wait_ms": 0.1}})]
        orders = {field: [-1, -1] for field in policy.BENEFITS}
        orders[policy.TPOT] = centers
        from unittest.mock import patch

        with patch("g4_metrics.timing", return_value=(dict(valid=[1, 2, 3]), orders)):
            self.assertEqual(validate(pairs)["outcome"], "tpot_uncertain")

    def test_requires_an_exact_match_coverage_and_both_orders(self):
        row = good_row()
        args = dict(prefix=8192, suffix=4096, decodes=16, block=128, ready=True)
        table = {"8192/4096/16": row}
        self.assertEqual(policy.decide(table, **args)["mode"], "C")
        for change in (dict(ready=False), dict(prefix=4096), dict(suffix=3072), dict(decodes=8)):
            self.assertEqual(policy.decide(table, **{**args, **change})["mode"], "B1")
        for change in (dict(unsafe=True), dict(aligned=15), dict(focus_checked=False), dict(pairs=2)):
            table["8192/4096/16"] = {**row, **change}
            self.assertEqual(policy.decide(table, **args)["mode"], "B1")
        table["8192/4096/16"] = row
        for field in policy.BENEFITS:
            row["by_order"][field] = [-1.0, 0.1]
            self.assertEqual(policy.decide(table, **args)["reason"], field)
            row["by_order"][field] = [-1.0, -1.0]
        for values, result in (
            ([0.1, 0.2], "tpot_regression"),
            ([-0.3, None], "order_coverage"),
            ([0.1, -0.1], "admit"),
        ):
            row["by_order"][policy.TPOT] = values
            self.assertEqual(policy.decide(table, **args)["reason"], result)


def _capture(t, mode, folder, config):
    turns = capture_arm(folder, config, t["suffix"], physical=mode)
    # Deterministic virtual times. A masked slowdown in validation must never feed back into calibration.
    cost = 40 if mode == "B1" else 50 if t["suffix"] == 2048 or t["phase"] == "validation" else 20
    base = (t["index"] + 1) * 1_000_000_000

    def stream(row, send, first, delay=0):
        chunks = [[base + (first + j + (delay if j >= 32 else 0)) * 1_000_000, 1] for j in range(row["n_tokens"])]
        row.update(
            send_ns=base + send * 1_000_000,
            first_ns=chunks[0][0],
            last_ns=chunks[-1][0],
            done_ns=chunks[-1][0] + 1000,
            chunks=chunks,
        )

    stream(turns["prime"], 0, 1)
    for row in turns["bg"]:
        stream(row, 40, 50, cost)
    stream(turns["append"], 82, 82 + cost)
    stream(turns["reuse"], 300, 301)
    return turns


def _records(folder, t, turns, decision):
    phase, n = t["phase"], t["background"]
    worker = read(folder / "worker.json")
    label = t.get("g4_candidate", "S") if worker["mode"] == "C" else "B1"
    data = dict(order=worker["peers"], mlp_rows=[heights(label, n, t["suffix"] // 2)] * LAYERS)
    if phase == "trace":
        a = "a" * 64
        layers = [{f: [a] * n for f in (*STAGES, "history", "written")} for _ in range(LAYERS)]
        if label == "S" and t["cell"] == 2 and t["pair"] == 2:
            layers[0]["gate_up_out"][0] = "b" * 64
        data.update(layers=layers, hidden=[a] * n)
        if n > FOCUS:
            data["tail"] = dict(
                request=data["order"][FOCUS],
                widths=[16] * 95,
                rows=[16] * 95,
                slots=[FOCUS] * 95,
                positions=list(range(288, 383)),
                ids=list(range(32, 127)),
                hidden=[a] * 95,
            )
    append = turns["append"]
    worker.update(phase=phase, g4_label=label, g4=data, mixed_ms=(append["first_ns"] - append["send_ns"]) / 1e6 - 1)
    if "g4_candidate" in t:
        from g4_plan import R_STAGES, REPLAYS

        worker["g4_candidate"] = t["g4_candidate"]
        rows = n + (t["suffix"] if label in ("B1", "OM", "OS") else t["suffix"] // 2)
        data["o_rows"] = [rows] * LAYERS
        if phase == "trace":
            for layer in data["layers"]:
                layer.update({f: ["a" * 64] * n for f in R_STAGES if f not in layer})
            if label == "B1":
                replay = {k: [["a" * 64] * n for _ in range(LAYERS)] for k in REPLAYS}
                replay["S"][3][0] = "b" * 64
                if t["cell"] == 2 and t["pair"] == 2:
                    replay["repeat_o"][0][0] = "c" * 64
                data["replay"] = replay
    if decision:
        worker["decision"] = decision
        save(folder / "entry.json", worker)
        if worker["mode"] == "C":
            save(folder / "accepted.json", ticket(worker))
            worker["admission_wait_ms"] = 0.2
    save(folder / "worker.json", worker)


class AutoFixture(FourArmFixture):
    async def _benchmark(self, args, mode, folder, **kw):
        t = read(self.root / "current.json")
        self.assertEqual(mode, t["mode"])
        decision = None
        if t["phase"] != "validation":
            self.assertFalse((self.root / "profile.json").exists())
        if mode == "AUTO":
            table = read(self.root / "profile.json")["table"]
            decision = policy.decide(
                table, prefix=8192, suffix=kw["suffix"], decodes=args.background, block=128, ready=True
            )
            mode = decision["mode"]
        self.last = await asyncio.to_thread(
            make_trial,
            self.root,
            dict(vars(args), model=str(args.model)),
            self.plan,
            t,
            capture=partial(_capture, t, mode),
        )
        _records(folder, t, self.last, decision)
        return self.last


class TestG4(AutoFixture):
    expected_status = "G4_REVIEW"

    def test_freeze_before_auto_and_reject_stale_or_unacknowledged_splits(self):
        out, report = self.run_review(launch_g4.main, None)
        self.assertEqual(report["frozen_after_trials"], 72)
        self.assertEqual(report["trials_completed"], 120)
        self.assertEqual(report["auto_modes"], dict(B1=12, C=12))
        self.assertGreater(report["auto_switches"], 0)
        self.assertEqual(report["link"]["calls"], 29 + 48 * 58)
        self.assertEqual(report["cells"][2]["reason"], "accuracy")
        self.assertEqual(report["cells"][0]["mode"], "C")
        self.assertFalse(report["cells"][0]["validation"]["tpot_lower_both_orders"])
        self.assertEqual(report["cells"][0]["validation"]["outcome"], "mixed_step_uncertain")
        self.assertEqual(report["cells"][0]["status"], "REVIEW")
        self.assertEqual(report["cells"][2]["validation"]["outcome"], "native_control")
        self.assertEqual(report["cells"][0]["validation"]["metrics"][policy.TPOT][3], 0)
        self.assertEqual(report["cells"][0]["calibration"]["metrics"][policy.TPOT][3], 4)
        first = next(t for t in self.sequence if t["mode"] == "AUTO" and t["cell"] == 0)
        folder = trial_dir(self.root, first)
        for path, key in (
            (self.root / "profile.json", "table"),
            (folder / "accepted.json", "request"),
            (folder / "worker.json", "decision"),
        ):
            original = read(path)
            save(path, {**original, key: {}})
            self.assertEqual(verify(out)["status"], "G4_FAIL", str(path))
            save(path, original)
