# SPDX-License-Identifier: Apache-2.0
"""Exercise a real worker append with a miniature, deliberately shape-sensitive projection."""

from __future__ import annotations

import importlib
import json
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from copy import deepcopy
from queue import Queue
from unittest.mock import patch

import torch
from g1_split import helper_forward
from g12_projection import ProjectionTrace
from test_g1_split import L, Wire
from test_g11_replay import ReplayFixture


class Projection(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.eye(L.hidden, dtype=torch.bfloat16))
        self.bias = None
        self.inputs = []

    def forward(self, x):
        self.inputs.append(x.detach().clone())
        out = x @ self.weight.T
        if len(x) == L.half:
            out[:, 1] += 1
        return out, None


class TestProjection(ReplayFixture):
    def setUp(self):
        super().setUp()
        self.cls = importlib.import_module("g12_worker").G12Worker.append_cls
        self.op = Projection()
        self.model.model.layers[0].self_attn.o_proj = self.op
        self.helper.model.layers[0].self_attn.o_proj = deepcopy(self.op)

    def run_step(self, mode):
        step = self.step(mode, self.cls)
        with step.model_step():
            hidden = self.model(input_ids=self.ids[8:], positions=self.positions)
        return hidden, step.record

    def test_padding_views_and_real_split(self):
        original, b1 = self.run_step("B1")
        report = json.loads((self.folder / "projection.json").read_text())
        self.assertEqual(report["status"], "G12_DIFF")
        self.assertEqual(len(self.calls), 1)  # Native attention only.
        x, full, left, right, clone_l, clone_r, pad_l, pad_r, again = self.op.inputs
        for y in (full, again, torch.cat((left, right)), torch.cat((clone_l, clone_r)), pad_l + pad_r):
            self.assertTrue(torch.equal(x, y))
        self.assertFalse(pad_l[L.half :].any() or pad_r[: L.half].any())
        views = report["replay_inputs"]
        self.assertGreater(views["B"][1]["offset"], 0)
        self.assertEqual(views["C"][1]["offset"], 0)
        repeated, b2 = self.run_step("B2")
        self.assertTrue(torch.equal(original, repeated))
        self.assertEqual(b1["layer0"], b2["layer0"])
        self.assertEqual(len(self.op.inputs), 10)
        self.assertFalse((self.folder / "replay.json").exists())

        observer = ProjectionTrace("H", L)
        wire = [Queue(), Queue()]
        d, h = Wire(0, wire), Wire(1, wire)

        def run_h():
            ids = h(0, (4,))
            with observer.projections(self.helper):
                last, _ = helper_forward(self.helper, ids, self.positions[4:], h, L, observer=observer)
            h(1, (1, 8), last)

        with ThreadPoolExecutor(max_workers=1) as pool, patch.object(self.worker, "link", lambda *_: nullcontext(d)):
            peer = pool.submit(run_h)
            _, split = self.run_step("C")
            peer.result()
        self.assertTrue(json.loads((self.folder / "open.json").read_text())["trace_projection"])
        self.assertEqual(observer.metadata["weight_sha256"], b1["projection"]["weight_sha256"])
        for side, trace in {**split["layer0"], **observer.records}.items():
            hashes = report["output_sha256"]
            self.assertEqual(report["input_sha256"][side], trace["o_input"])
            self.assertEqual(hashes["B"][side], trace["o_output"])
            self.assertEqual(hashes["C"][side], trace["o_output"])
            self.assertNotEqual(hashes["A"][side], trace["o_output"])
            self.assertEqual(hashes["D"][side], b1["layer0"][side]["o_output"])

    def test_failure_restores_real_projection(self):
        self.op.tp_size = 2
        with self.assertRaisesRegex(ValueError, "single-rank"):
            self.run_step("B1")
        self.assertNotIn("forward", vars(self.op))
        self.assertFalse(self.op._forward_hooks)
        self.assertFalse(self.op._forward_pre_hooks)
        self.assertFalse((self.folder / "projection.json").exists())
        self.op.tp_size = 1
        _, b2 = self.run_step("B2")
        self.assertEqual(len(self.op.inputs), 1)
        self.assertIn("projection", b2)
