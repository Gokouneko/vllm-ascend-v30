# SPDX-License-Identifier: Apache-2.0
"""Exercise native-only captures, per-slot and per-shard accounting, and candidate screening on CPU."""

import io
import sys
import tempfile
import unittest
from contextlib import redirect_stderr
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch

import g5_verify
import g56_probe
import launch_g5
import torch
from g5_plan import save, trial_dir, trials
from g56_plan import LAYERS, PROJECTIONS
from test_g5_verify import _capture, _load
from test_launch_g1 import SHADOW


class Projection(torch.nn.Module):
    def __init__(self, name, total):
        super().__init__()
        self.name, self.total = name, total

    def forward(self, x):
        y = x.clone()
        if self.name == "out" and len(x) < self.total:
            y[0, 0] += 1
        return y, None


def _model(rows):
    blocks = []
    for _ in LAYERS:
        qkv, out, gate, down = [Projection(name, rows) for name in PROJECTIONS]
        blocks.append(NS(self_attn=NS(qkv_proj=qkv, o_proj=out), mlp=NS(gate_up_proj=gate, down_proj=down)))
    return NS(model=NS(layers=blocks))


def _simulate(trial, blocks):
    total = trial["suffix"] + 8
    model = _model(total)
    x = torch.ones(total, 4, dtype=torch.bfloat16)
    with g56_probe.capture(model, total) as snapshot:
        for layer in model.model.layers:
            for mod in (layer.self_attn.qkv_proj, layer.self_attn.o_proj, layer.mlp.gate_up_proj, layer.mlp.down_proj):
                y, _ = mod(x)
                y.zero_()
        x.add_(1)

    def operator(mod, backend):
        def apply(t):
            if mod.name == "gate" and backend != 128:
                return t + 1
            return t

        return apply

    with patch("g56_probe.make_linear", operator), patch("g56_probe.make_tiled", operator):
        return snapshot.replay(8, trial, blocks)


class TestG56Replay(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def args(self, *options):
        argv = [
            "--g56",
            "--model",
            "/private/m",
            "--exp-dir",
            str(SHADOW),
            "--out",
            str(self.root),
            "--dry-run",
            *options,
        ]
        with patch.object(sys, "path", sys.path[:]):
            return vars(launch_g5.parse(argv))

    def archive(self, *opts):
        spec = self.args(*opts)
        save(self.root / "plan.json", spec)
        spec = _load(self.root / "plan.json")
        for t in trials(spec):
            _capture(self.root, dict(spec, seed=t["seed"]), t)
            path = trial_dir(self.root, t) / "worker.json"
            save(path, dict(_load(path), g56=_simulate(t, spec["tile_k"])))
        return path

    def test_two_inputs_and_projection_intersection(self):
        self.archive()
        report = g5_verify.verify(self.root)
        self.assertEqual((report["status"], report["trials"], report["pcp_trials"]), ("G56_PASS", 2, 0))
        self.assertTrue(report["native_replay_exact"])
        self.assertEqual(report["matching_operators"]["gate"], ["original", "k128"])
        self.assertNotIn("original", report["matching_operators"]["out"])
        for c in report["cases"]:
            self.assertEqual(c["owner"], 7)
            for entry in c["layers"]:
                checks = entry["projections"]["out"]["comparisons"]["original"]
                self.assertEqual(checks["native_vs_full"]["different"], 0)
                self.assertEqual(checks["native_vs_split"]["shards"], [0] + [1] * (c["replay_width"] - 1))
                self.assertEqual(checks["native_vs_split"]["decode"], [1] + [0] * 7)
                self.assertEqual(checks["full_vs_split"]["max_abs"], 1.0)
                self.assertEqual(checks["split_vs_repeat"]["different"], 0)
                gate = entry["projections"]["gate"]["comparisons"]["triton"]
                self.assertEqual(gate["full_vs_split"]["different"], 0)
                self.assertEqual(gate["native_vs_split"]["different"], (8 + c["suffix"]) * 4)

    def test_changed_reference_and_corrupt_receipt(self):
        path = self.archive("--tile-k", "64", "--devices", "3")
        data = _load(path)
        comparisons = data["g56"]["layers"][0]["projections"]["out"]["comparisons"]
        self.assertEqual(set(comparisons), {"original", "triton", "k64"})
        original = comparisons["original"]
        original["native_vs_full"] = original["native_vs_split"]
        save(path, data)
        report = g5_verify.verify(self.root)
        self.assertEqual(report["status"], "G56_REVIEW")
        self.assertFalse(report["native_replay_exact"])
        original["native_vs_split"]["shards"] = [1]
        save(path, data)
        with self.assertRaisesRegex(ValueError, "difference counts"):
            g5_verify.verify(self.root)

    def test_no_pcp_or_padding_in_replay(self):
        for opts in (
            ["--devices", "4,5"],
            ["--tile-k", "64,64"],
            ["--tile-k", "512"],
            ["--pad-projections"],
            ["--linear-backend", "ascendc"],
        ):
            with self.subTest(opts=opts), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                self.args(*opts)

    def test_missing_probe_cleanup_signed_zero_and_nan(self):
        model = _model(2056)
        with g56_probe.capture(model, 2056) as snapshot:
            pass
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            snapshot.replay(8, trials(self.args())[1], [128])
        self.assertFalse(model.model.layers[0].mlp.down_proj._forward_hooks)
        x = torch.zeros(10, 2, dtype=torch.bfloat16)
        y = x.clone()
        y[1, 0] = -0.0
        row = g56_probe._delta(g56_probe._bits(x), g56_probe._bits(y), 8, 2)
        self.assertEqual((row["different"], row["numeric"]), (1, 0))
        y[0, 1] = float("nan")
        with self.assertRaisesRegex(ValueError, "Non-finite"):
            g56_probe._bits(y)
