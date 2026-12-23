# SPDX-License-Identifier: Apache-2.0
"""Check G5.8 owner and helper bindings with CPU layers and recorded backend calls."""

import importlib
import os
from pathlib import Path
from unittest.mock import patch, sentinel

import torch
from g1_split import temporary_method
from g2_bootstrap import engine
from g5_plan import WAKE_MATCH
from g55_ops import operators
from g55_plan import MODULES
from g58_plan import GATES, MASKS
from test_g2_layout import CFG
from test_g2_worker import WorkerFixture
from test_g5_worker import instrument
from test_g55_ops import MLP


def _trial(arm):
    return dict(arm=arm, operators=list(MASKS[arm]), gate_impl=GATES[arm], projections=[], pad_projections=False)


class TestG58Ops(WorkerFixture):
    def setUp(self):
        super().setUp()
        instrument(self.model)
        self.modules = []
        for block in self.model.model.layers:
            block.mlp = MLP()
            attn = block.self_attn
            self.stack.enter_context(temporary_method(attn.attn, "forward", lambda q, k, v: q))
            self.modules.append((attn.qkv_proj, attn.o_proj, block.mlp.gate_up_proj, block.mlp.down_proj))

    def test_worker_selects_fresh_operator_plan_on_every_owner_and_helper(self):
        g5 = importlib.import_module("g5_worker")
        root = self.folder.parent
        devices = [4, 5, 6, 7]
        spec = dict(
            experiment="G5",
            g58=True,
            linear_backend="triton",
            model="tiny",
            devices=devices,
            owners=devices,
            p_device=8,
            wake_match=WAKE_MATCH,
            rules="2048:2,4096:4",
            lengths=[2048, 4096],
            background=8,
            bg_output=128,
            seed=19886,
            link_port=29587,
            pad_projections=False,
        )
        g5.save(root / "plan.json", spec)
        pool = g5.topology(spec)
        workers = {d: g5.G5Worker() for d in devices}
        for trial in g5.trials(spec):
            route = g5.resolve(pool, trial, trial["suffix"])
            g5.save(root / "current.json", dict(index=trial["index"]))
            for device, worker in workers.items():
                with (
                    patch.object(Path, "cwd", return_value=root / f"d{device}"),
                    patch.dict(os.environ, ASCEND_RT_VISIBLE_DEVICES=str(device)),
                ):
                    self.assertEqual(worker._select(), device in route.members)
                if device in route.members:
                    self.assertEqual(worker._active_spec["g54_trial"], trial)
                    self.assertEqual(worker._active_spec["g54_width"], pool.rules[trial["suffix"]])
                    self.assertFalse(worker._active_spec["pad_projections"])
                    worker._g2_done = True

    def test_only_gate_uses_output_channel_split(self):
        g5 = importlib.import_module("g5_worker")
        groups = engine("groups")
        n, suffix = 2, 2 * CFG.half
        for width in (2, 4):
            for arm, gate in GATES.items():
                rules = {} if arm.startswith("native") else {suffix: width}
                route = groups.FixedGroups(range(4), rules, CFG.block).route(3, suffix)
                spec = dict(
                    background=n,
                    g58=True,
                    linear_backend="triton",
                    pad_projections=False,
                    g54_trial=_trial(arm),
                    g54_width=width,
                )
                for rank in range(route.width):
                    start = n + rank * route.shard if rank else 0
                    stop = n + (rank + 1) * route.shard
                    with (
                        self.subTest(arm=arm, width=width, rank=rank),
                        patch("g57_linear.linear_for", return_value=sentinel.n6144) as factory,
                        patch("g55_ops.make_linear", side_effect=lambda module, backend: lambda x: x) as linear,
                    ):
                        with g5.projections(self.model, spec, route, rank) as receipt:
                            self.model(self.ids[start:stop], self.positions[start:stop])
                        if gate == "n6144":
                            factory.assert_called_once_with("n6144")
                        else:
                            factory.assert_not_called()
                        selected = [] if gate == "original" else ["qkv", "out", "gate"]
                        gate_backend = sentinel.n6144 if gate == "n6144" else "triton"
                        expected = []
                        for qkv, out, gate_up, down in self.modules:
                            if selected:
                                expected.extend([(qkv, "triton"), (out, "triton"), (gate_up, gate_backend)])
                            for module in (qkv, out, gate_up, down):
                                self.assertNotIn("forward", vars(module))
                        self.assertEqual([call.args for call in linear.call_args_list], expected)
                        self.assertEqual(
                            receipt["g55"],
                            dict(
                                backend="triton",
                                gate_impl=gate,
                                operators=selected,
                                rows=stop - start,
                                counts={name: CFG.layers if name in selected else 0 for name in MODULES},
                            ),
                        )
                        self.assertEqual(receipt["layer_zero"]["rank"], rank)
                        self.assertFalse(any(receipt["counts"].values()))

    def test_reject_invalid_choices_before_entering_forward(self):
        for backend, change in (
            ("triton", dict(gate_impl="triton")),
            ("triton", dict(operators=list(MODULES))),
            ("triton", dict(pad_projections=True)),
            ("ascendc", {}),
        ):
            trial = dict(_trial("n6144"), **change)
            with (
                self.subTest(backend=backend, change=change),
                self.assertRaisesRegex(ValueError, "G5.8 operator"),
                operators(self.model, trial, backend, 4, g58=True),
            ):
                self.fail("Invalid operator plan accepted")

    def test_gate_failure_restores_every_binding(self):
        with (
            self.assertRaisesRegex(RuntimeError, "gate failure"),
            patch("g55_ops.make_linear", side_effect=RuntimeError("gate failure")),
            operators(self.model, _trial("n6144"), "triton", 4, g58=True),
        ):
            self.modules[0][2](torch.ones(4, 4))
        for modules in self.modules:
            for module in modules:
                self.assertNotIn("forward", vars(module))
