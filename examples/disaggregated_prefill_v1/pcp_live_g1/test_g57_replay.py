# SPDX-License-Identifier: Apache-2.0
"""Test the projection experiment with original mixed inputs, virtual devices and a tiny CPU model."""

import io
import sys
import tempfile
import unittest
from contextlib import redirect_stderr
from pathlib import Path
from unittest.mock import patch

import g5_verify
import g56_probe
import g57_probe
import g57_verify
import launch_g5
import torch
from g5_plan import save, trial_dir, trials
from g57_plan import PROJECTIONS
from test_g5_verify import _capture, _load
from test_g56_replay import _model
from test_launch_g1 import SHADOW


def _gate(x):
    # Mimic a row-placement effect in the old full-batch result.
    y = x.clone()
    y[0, 0] += 1
    return y, None


def _simulate(spec, trial):
    rows = trial["suffix"] + 8
    x = torch.ones((rows, 4), dtype=torch.bfloat16)
    x[0, 1] = 2
    model = _model(rows)
    with g56_probe.capture(model, rows, PROJECTIONS) as snapshot:
        for block in model.model.layers:
            block.mlp.gate_up_proj.forward = _gate
            for mod in (block.self_attn.qkv_proj, block.self_attn.o_proj, block.mlp.gate_up_proj, block.mlp.down_proj):
                mod.bias = None
                mod.weight = torch.eye(4, dtype=torch.bfloat16)
                out, _ = mod(x)
                out.zero_()

    def make(mod, name):
        def forward(z):
            if mod.name == "gate" and name == "nd" and z[0, 1] == 2:
                return _gate(z)
            if mod.name == "gate" and name == "n1024" and z[0, 1] == 2 and len(z) == 1032:
                return _gate(z)
            return z

        return forward

    with (
        patch("g57_probe._nd", lambda t: t),
        patch("g57_probe.make_linear", make),
        patch("g57_probe.linear_for", lambda t: t),
    ):
        return g57_probe.replay(snapshot, 8, trial, spec)


class TestG57Replay(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        shapes = patch.dict(g57_verify.SHAPES, {name: (4, 4) for name in PROJECTIONS})
        shapes.start()
        self.addCleanup(shapes.stop)

    def args(self, *options):
        argv = [
            "--g57",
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
        save(self.root / "plan.json", self.args(*opts))
        spec = _load(self.root / "plan.json")
        for trial in trials(spec):
            _capture(self.root, dict(spec, seed=trial["seed"]), trial)
            path = trial_dir(self.root, trial) / "worker.json"
            save(path, dict(_load(path), g57=_simulate(spec, trial)))
        return path

    def test_position_effect_and_reference(self):
        self.archive()
        report = g5_verify.verify(self.root)
        self.assertTrue(report["native_replay_exact"])
        self.assertEqual(report["status"], "G57_PASS")
        self.assertEqual(report["matching_operators"]["gate"], ["nd"])
        self.assertIn("splitk4", report["matching_operators"]["out"])
        for c in report["cases"]:
            self.assertEqual(c["owner"], 7)
            self.assertEqual(c["split_matches_native"]["gate"], ["n1024", "nd"])
            for row in c["layers"]:
                gate = row["projections"]["gate"]
                self.assertIn(["nd", "n1024"], gate["equal_split_groups"])
                self.assertEqual(gate["reference"]["triton_only"], 1)
                self.assertEqual(gate["reference"]["native_only"], 0)
                self.assertEqual(gate["full_vs_unshifted"]["original"]["different"], 2)
                self.assertEqual(gate["full_vs_unshifted"]["triton"]["different"], 0)
                self.assertEqual(gate["native_vs_triton_bins"][0], [1])
                self.assertEqual(gate["comparisons"]["original"]["native_vs_split"]["different"], c["replay_width"] - 1)
                self.assertEqual(row["projections"]["out"]["reference"]["checked"], 0)

    def test_controls_and_subset(self):
        path = self.archive("--no-split-k", "--devices", "5")
        report = g5_verify.verify(self.root)
        self.assertNotIn("splitk2", report["matching_operators"]["out"])
        self.assertTrue(all(case["owner"] == 5 for case in report["cases"]))
        worker = _load(path)
        pairs = worker["g57"]["layers"][0]["projections"]["gate"]["comparisons"]
        pairs["original"]["native_vs_full"] = pairs["original"]["native_vs_split"]
        save(path, worker)
        report = g5_verify.verify(self.root)
        self.assertEqual(report["status"], "G57_REVIEW")
        self.assertFalse(report["native_replay_exact"])

    def test_reject_incomplete_evidence(self):
        path = self.archive()
        raw = _load(path)
        node = raw["g57"]["layers"][0]["projections"]["gate"]
        for obj, field in (
            (node["comparisons"], "n6144"),
            (node["full_vs_unshifted"], "triton"),
            (node["reference"], "both"),
            (node["native_vs_triton_bins"], 0),
        ):
            value = obj.pop(field)
            save(path, raw)
            with self.assertRaises(ValueError):
                g5_verify.verify(self.root)
            if isinstance(obj, list):
                obj.insert(field, value)
            else:
                obj[field] = value

    def test_invalid_flags(self):
        for args in (["--devices", "4,7"], ["--tile-k", "128"], ["--pad-projections"], ["--linear-backend", "ascendc"]):
            with self.subTest(args=args), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                self.args(*args)
