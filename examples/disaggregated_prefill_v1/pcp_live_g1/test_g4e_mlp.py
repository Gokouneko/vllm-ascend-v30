# SPDX-License-Identifier: Apache-2.0
"""Exercise the G4E inner projection wrappers on small, width-changing BF16 layers."""

from __future__ import annotations

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from g4e_mlp import MLPProbe


class Projection(torch.nn.Module):
    def __init__(self, gate):
        super().__init__()
        self.gate = gate
        self.seen = []
        self.adjust = None

    def forward(self, x):
        self.seen.append(x.clone())
        y = torch.cat((x, torch.zeros_like(x)), dim=1) if self.gate else x[:, :2].clone()
        if self.adjust:
            self.adjust(y)
        return (y, None) if self.gate else y


class MLP(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.gate_up_proj = Projection(True)
        self.down_proj = Projection(False)

    def forward(self, x):
        gate, bias = self.gate_up_proj(x)
        if bias is not None:
            raise ValueError("unexpected bias")
        return self.down_proj(gate + 7)


def _setup(side="H", count=1, *, select=False):
    layers = [SimpleNamespace(mlp=MLP()) for _ in range(count)]
    n, suffix = 2, 8
    rows, offset = (4, 6) if side == "H" else (6, 0)
    grid = [[[rows, rows, 0]], [[rows - 2, rows - 2, 0], [2, 3, 1]], [[rows, 10, offset]]]
    selected = dict(gate_up=grid[1], down=grid[2]) if select else None
    with patch("g4e_mlp.candidates", return_value=grid):
        probe = MLPProbe(layers, side, n, suffix, selected=selected)
    x = torch.arange(1, rows * 2 + 1).reshape(rows, 2).bfloat16()
    if not select:
        padded = x.new_zeros((10, 2))
        padded[offset : offset + rows] = x
        x = padded
    return probe, [layer.mlp for layer in layers], x


def _observe(mlp):
    calls = []
    for module in (mlp.gate_up_proj, mlp.down_proj):
        module.register_forward_pre_hook(lambda _m, args: calls.append(len(args[0])))
        module.register_forward_hook(lambda _m, _args, y: calls.append(len(y[0] if isinstance(y, tuple) else y)))
    return calls


class TestMLPProbe(unittest.TestCase):
    def test_scan_active_h_rows_including_last_bf16_bit_and_unstable_control(self):
        probe, layers, x = _setup(count=3)
        calls = [_observe(mlp) for mlp in layers]

        def flip_zero(y):
            if len(y) == 3:
                y[-1, -1] = -0.0

        def alter_control(y):
            if len(y) == 10 and len(layers[0].down_proj.seen) > 1:
                y[-1, 0] += 1

        layers[1].gate_up_proj.adjust = flip_zero
        layers[0].down_proj.adjust = alter_control
        with probe.installed():
            for layer in layers:
                self.assertTrue(torch.equal(layer(x), x + 7))
        report = probe.finish()
        self.assertEqual(report["counts"], {"gate_up": [[10]] * 3, "down": [[10]] * 3})
        self.assertEqual(report["first_bad"], dict(gate_up=[None, 1, None], down=[None, None, 0]))
        self.assertEqual(calls, [[10] * 4] * 3)
        self.assertEqual([len(s) for s in layers[2].gate_up_proj.seen], [10, 4, 10])
        self.assertEqual([len(s) for s in layers[2].down_proj.seen], [10, 4, 2, 3, 10])
        self.assertTrue(torch.equal(layers[0].gate_up_proj.seen[1], x[6:]))
        self.assertTrue(torch.equal(layers[0].down_proj.seen[1][:, :2], x[6:] + 7))

    def test_d_scan_checks_first_decode_row_and_does_not_feed_replays_to_down(self):
        probe, (mlp,), x = _setup("D")

        def alter_decode(y):
            if len(y) == 6:
                y[0, 0] += 1

        mlp.gate_up_proj.adjust = alter_decode
        with probe.installed():
            self.assertTrue(torch.equal(mlp(x), x + 7))
        self.assertEqual(probe.finish()["first_bad"], dict(gate_up=[0, None, None], down=[None] * 3))

    def test_selected_runs_only_physical_segments_but_hooks_see_local_rows(self):
        for side in ("D", "H"):
            probe, (mlp,), x = _setup(side, select=True)
            calls = _observe(mlp)
            with self.subTest(side=side), probe.installed():
                self.assertTrue(torch.equal(mlp(x), x + 7))
            self.assertEqual(probe.finish(), dict(counts=dict(gate_up=[[len(x) - 2, 3]], down=[[10]])))
            self.assertEqual(calls, [len(x)] * 4)
            a, b = mlp.gate_up_proj.seen
            self.assertTrue(torch.equal(a, x[:-2]))
            self.assertTrue(torch.equal(b[1:], x[-2:]))
            self.assertEqual(b[0].count_nonzero().item(), 0)
            (down,) = mlp.down_proj.seen
            expected = x.new_zeros((10, 2))
            offset = 6 if side == "H" else 0
            expected[offset : offset + len(x)] = x + 7
            self.assertTrue(torch.equal(down[:, :2], expected))
            self.assertNotIn("forward", vars(mlp.down_proj))

    def test_replay_mutation_fails_and_restores_original_binding(self):
        for key in ("input", "output"):
            probe, (mlp,), x = _setup()
            live = []

            def mutate(y, key=key, live=live, x=x):
                if not live:
                    live.append(y)
                elif len(y) == 4:
                    victim = x if key == "input" else live[0]
                    victim[-1, 0] += 1

            mlp.gate_up_proj.adjust = mutate
            with (
                self.subTest(key=key),
                self.assertRaisesRegex(ValueError, f"modified the live {key}"),
                probe.installed(),
            ):
                mlp(x)
            self.assertNotIn("forward", vars(mlp.gate_up_proj))
            with self.assertRaisesRegex(ValueError, "Incomplete"):
                probe.finish()

    def test_wrong_height_or_repeat_rejected(self):
        probe, (mlp,), x = _setup(select=True)
        with probe.installed():
            with self.assertRaisesRegex(ValueError, "Unexpected MLP layer"):
                mlp(x[:-1])
            mlp(x)
            with self.assertRaisesRegex(ValueError, "Unexpected MLP layer"):
                mlp(x)
