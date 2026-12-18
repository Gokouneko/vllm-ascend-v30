# SPDX-License-Identifier: Apache-2.0
"""Check real MLP chunk assembly and drive the four-arm launcher with simulated NPU receipts."""

from __future__ import annotations

import asyncio
import io
import json
import tempfile
import unittest
from collections import Counter
from contextlib import redirect_stdout
from functools import partial
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch

import g32_verify
import launch_g1
import launch_g3
import launch_g33
import torch
from g1_verify import LAYERS, digest
from g3_plan import suite_trials
from g22_plan import cache_salt, trial_dir
from g32_plan import FOCUS
from g33_plan import STAGES, rows
from g33_probe import MLPProbe
from g33_verify import MLP, verify
from test_g2_layout import CFG
from test_g2_verify import save
from test_g3_sizes import capture_arm
from test_g3_verify import _close_link, _streaming_client
from test_g22_verify import make_trial, read
from test_launch_g1 import SHADOW


class HeightLinear(torch.nn.Module):
    def forward(self, x):
        return x + len(x), None


class Dense(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.gate_up_proj = HeightLinear()
        self.down_proj = HeightLinear()

    def forward(self, x):
        up, _ = self.gate_up_proj(x)
        out, _ = self.down_proj(2 * up)
        return out


class TestMLP(unittest.TestCase):
    def test_live_decode_and_tail_use_distinct_heights_and_replay_is_observational(self):
        block = NS(mlp=Dense(), self_attn=NS(qkv_proj=torch.nn.Identity(), o_proj=torch.nn.Identity()))
        model = NS(model=NS(layers=[block]))
        for label, heights in (("B1", [10]), ("C", [6]), ("M", [10]), ("S", [4, 2])):
            probe = MLPProbe(label, label != "B1", 2, CFG)
            x = torch.arange(probe.rows * CFG.hidden, dtype=torch.bfloat16).reshape(probe.rows, -1)
            with self.subTest(label=label), self.assertRaisesRegex(ValueError, "order"), probe.installed(model):
                y = block.mlp(x)
                expected = 2 * x + 3 * heights[0]
                if label == "S":
                    expected[4:] = 2 * x[4:] + 6
                self.assertTrue(torch.equal(y, expected))
                self.assertEqual(probe.counts, [heights])
                for name, n in (("repeat", heights[0]), ("short", 6), ("padded", 10), ("head", 4), ("decode", 2)):
                    self.assertTrue(torch.equal(probe.replay[name]["mlp_out"], 2 * x[:2] + 3 * n))
                block.mlp(x)
            self.assertNotIn("forward", vars(block.mlp))
            self.assertFalse(block.mlp.down_proj._forward_pre_hooks)
            self.assertFalse(block.mlp.gate_up_proj._forward_hooks)


def _receipts(folder, trial):
    path = folder / "requests.jsonl"
    worker = read(folder / "worker.json")
    requests = [json.loads(line) for line in path.read_text().splitlines()]
    label, group = trial["g33_label"], trial["pair"]
    slot = trial["index"] % 16
    focus = requests[FOCUS + 1]
    focus["output_ids"][31] = worker["decode_ids"][slot] = 31000
    split = label == "C" or (label == "S" and group == 3)
    if split:
        focus["output_ids"][44] = 31001
    focus["output_sha256"] = digest(focus["output_ids"])
    path.write_text("".join(json.dumps(row) + "\n" for row in requests))

    a, b = "a" * 64, "b" * 64
    layers = [{field: [a] * 16 for field in (*STAGES, "history", "written")} for _ in range(LAYERS)]
    hidden = [a] * 16
    if split:
        for field in ("down_out", "mlp_out"):
            layers[0][field][slot] = b
        layers[1]["written"][slot] = hidden[slot] = b
    if group == 1 and label == "M":
        layers[8]["history"][slot] = b
    if group == 2 and label == "S":
        layers[2]["written"][slot] = b
    heights = rows(label, 16, 2048)
    sizes = dict(repeat=heights[0], short=2064, padded=4112, head=1040, decode=16)
    replay = {name: {f: [a] * 16 for f in MLP} for name in sizes}
    for name in sizes:
        if name == "short" or (name == "repeat" and split) or (name == "head" and group == 3):
            replay[name]["down_out"][slot] = replay[name]["mlp_out"][slot] = b
    worker.update(
        g33_label=label,
        g33=dict(mlp_rows=[heights] * LAYERS, layers=layers, hidden=hidden, replay=replay, replay_rows=sizes),
    )
    save(folder / "worker.json", worker)


class FourArmFixture(unittest.TestCase):
    def _resident(self, args, mode, *, worker_cls, prepare, workload, shadow):
        import run

        self.assertEqual(worker_cls, "g22_worker.G22Worker")
        self.root = args.out / mode
        self.root.mkdir()
        run.save(args.out / "config.json", vars(args))
        prepare(args, mode, self.root)
        self.plan = read(self.root / "g22.json")
        self.sequence = suite_trials(self.plan)
        asyncio.run(workload(args, mode, self.root))
        _close_link(self.root, self.sequence, self.last)

    async def _benchmark(self, args, mode, folder, **kw):
        t = read(self.root / "current.json")
        self.assertEqual(kw["cache_salt"], cache_salt(self.plan["nonce"], t["index"]))
        if t["index"] and t["index"] % 4 == 0:
            self.assertEqual(read(args.out / "partial.json")["trials_completed"], t["index"])
        self.last = await asyncio.to_thread(
            make_trial,
            self.root,
            dict(vars(args), model=str(args.model)),
            self.plan,
            t,
            capture=partial(capture_arm, suffix=kw["suffix"]),
        )
        self.receipts(folder, t)
        return self.last

    def check_checkpoint(self, cells, checkpoint):
        self.assertEqual(cells, checkpoint)

    @patch("test_g3_sizes._http_client", _streaming_client)
    def run_review(self, launch, receipts):
        self.receipts = receipts
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        model = Path(tmp.name).resolve()
        (model / "config.json").write_text("{}")
        out = model / "run"
        with (
            patch.object(launch_g1.shutil, "which", return_value="vllm"),
            patch.object(launch_g1, "preflight"),
            patch.object(launch_g1, "run_mode", side_effect=self._resident),
            patch.object(launch_g3, "g2_client", NS(benchmark=self._benchmark)),
            patch.object(launch_g3.launch_g22, "_collect"),
            redirect_stdout(io.StringIO()),
            self.assertRaises(SystemExit) as status,
        ):
            launch(["--exp-dir", str(SHADOW), "--model", str(model), "--helper-device", "10", "--out", str(out)])
        self.assertEqual(status.exception.code, 1)
        report = read(out / "report.json")
        self.assertEqual(report["status"], self.expected_status, report.get("error") or report.get("errors"))
        self.check_checkpoint(report["cells"], read(out / "partial.json")["cells"])
        self.assertFalse((out / "SUCCESS").exists())
        return out, report


class TestG33(FourArmFixture):
    expected_status = "G33_REVIEW"

    def test_launcher_replay_correct_denominators_and_bad_split(self):
        out, report = self.run_review(launch_g33.main, _receipts)
        self.assertEqual(report["link"]["calls"], 29 + 27 * 58)
        self.assertEqual(
            Counter((t["arm"], t["trial"] % 4) for t in report["trials"][4:]),
            Counter({(k, i): 2 for k in ("B1", "C", "M", "S") for i in range(4)}),
        )
        cell = report["cells"][0]
        summary = cell["focus_summary"]
        self.assertEqual(summary["layer0_first"], {"down_out": 8})
        self.assertEqual(summary["layer0_replay_reproduced"], 8)
        self.assertEqual(summary["head_matches_b1"], 7)
        self.assertEqual(summary["M"]["matches_b1_all_stages"], 7)
        self.assertEqual(summary["S"]["matched"], 8)
        self.assertEqual(summary["S"]["matches_b1_output"], 7)
        self.assertEqual(summary["S"]["matches_b1_output_hidden_kv"], 6)
        self.assertEqual(summary["S"]["matches_c_output"], 1)
        self.assertEqual(cell["aligned_streams"]["matched"], 7)
        self.assertEqual(cell["aligned_streams"]["excluded"], {"ambiguous_slot": 120, "different_kv": 1})
        self.assertEqual(cell["aligned_streams"]["S"]["matches_b1_output_hidden_kv"], 5)
        for marker in ("31001", "output_ids", "b" * 64, "tpot", "ttft"):
            self.assertNotIn(marker, json.dumps(report))
        self.assertEqual(g32_verify.verify(out)["status"], "G32_FAIL")
        trial = next(t for t in self.sequence if t["g33_label"] == "S")
        path = trial_dir(self.root, trial) / "worker.json"
        worker = read(path)
        worker["g33"]["mlp_rows"][7] = [1024, 1040]
        save(path, worker)
        self.assertEqual(verify(out)["status"], "G33_FAIL")
