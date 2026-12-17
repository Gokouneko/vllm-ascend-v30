# SPDX-License-Identifier: Apache-2.0
"""CPU checks for the logical row offsets, projection contracts and step-local hooks in G4A."""

from __future__ import annotations

import unittest
from types import SimpleNamespace as NS
from unittest.mock import patch

import g4a_probe
import torch
from g4a_probe import AppendProbe, padded_projection
from g11_trace import fingerprint


class TestPaddedProjection(unittest.TestCase):
    def test_nonzero_offset_and_wider_tuple_output(self):
        x = torch.arange(1, 13).reshape(3, 4).bfloat16()

        def project(z):
            self.assertEqual(z.shape, (8, 4))
            self.assertFalse(z[:5].any())
            self.assertTrue(torch.equal(z[5:], x))
            return torch.cat((z, -z), dim=1), None

        y, bias = padded_projection(project, x, 8, 5)
        self.assertEqual(y.storage_offset(), 0)
        self.assertIsNone(bias)
        self.assertTrue(torch.equal(y, torch.cat((x, -x), dim=1)))
        with self.assertRaisesRegex(ValueError, "Unexpected padded"):
            padded_projection(project, x, 8, 5, preserve_width=True)
        for offset in (-1, 6):
            with self.subTest(offset=offset), self.assertRaisesRegex(ValueError, "offset"):
                padded_projection(project, x, 8, offset)


class Projection(torch.nn.Module):
    def __init__(self, name):
        super().__init__()
        self.name = name
        self.inputs = []

    def forward(self, x):
        self.inputs.append(x.clone())
        if self.name == "qkv":
            return torch.cat((x, x + 1), dim=1), None
        if self.name == "o":
            return x + 2, None
        return x + 4


class TestAppendProbe(unittest.TestCase):
    def setUp(self):
        self.cfg = NS(hidden=4, layers=3, half=3)
        self.layers = [
            NS(self_attn=NS(qkv_proj=Projection("qkv"), o_proj=Projection("o")), mlp=Projection("mlp"))
            for _ in range(self.cfg.layers)
        ]
        self.model = NS(model=NS(layers=self.layers))
        self.x = torch.arange(1, 33).reshape(8, 4).bfloat16()

    def _run(self, side, arm, x):
        probe = AppendProbe(self.model, self.cfg, 2, side, arm)
        with patch.object(g4a_probe, "fingerprint", side_effect=AssertionError("early host copy")), probe.installed():
            for layer in self.layers:
                qkv, _ = layer.self_attn.qkv_proj(x)
                out, _ = layer.self_attn.o_proj(qkv[:, :4])
                x = layer.mlp(out)
        return probe.finish()

    def test_each_arm_matches_both_native_spans_and_only_pads_selected_modules(self):
        baseline = self._run("B1", "B1", self.x)
        self.assertEqual(baseline["padded"], {})
        self.assertEqual(set(baseline["stages"]), {"D", "H"})
        for side, offset, rows in (("D", 0, 5), ("H", 5, 3)):
            x = self.x[offset : offset + rows]
            expected = baseline["stages"][side]
            self.assertEqual(expected["qkv_in"], fingerprint(x[-3:]))
            self.assertEqual(expected["next_qkv_in"], fingerprint(x[-3:] + 6))
            for arm in ("R", "Q", "F"):
                with self.subTest(side=side, arm=arm):
                    report = self._run(side, arm, x)
                    keys = set() if arm == "R" else {"qkv"}
                    if side == "H" and arm == "F":
                        keys.update(("o", "mlp"))
                    self.assertEqual(report["padded"], {k: [8, offset, rows, 3] for k in keys})
                    self.assertEqual(report["stages"], {side: expected})
                    for layer in self.layers:
                        for module in (layer.self_attn.qkv_proj, layer.self_attn.o_proj, layer.mlp):
                            y = module.inputs[-1]
                            self.assertEqual(len(y), 8 if module.name in keys else rows)
                            if module.name in keys:
                                self.assertFalse(y[:offset].any() or y[offset + rows :].any())
                            self.assertNotIn("forward", vars(module))
                            self.assertFalse(module._forward_pre_hooks or module._forward_hooks)

    def test_abort_restores_wrappers_and_incomplete_execution_is_rejected(self):
        probe = AppendProbe(self.model, self.cfg, 2, "H", "F")
        with self.assertRaisesRegex(ValueError, "Wrong layer order"), probe.installed():
            self.layers[1].self_attn.qkv_proj(self.x[-3:])
        self.assertNotIn("forward", vars(self.layers[1].self_attn.qkv_proj))
        with self.assertRaisesRegex(ValueError, "Missing padded projections"):
            probe.finish()
