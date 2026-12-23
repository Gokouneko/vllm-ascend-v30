# SPDX-License-Identifier: Apache-2.0
"""Run each G5.9 worker binding on CPU without exporting layer or reuse tensors."""

import importlib
import os
from pathlib import Path
from unittest.mock import patch, sentinel

import torch
from g1_split import temporary_method
from g55_plan import MODULES
from test_g2_layout import CFG
from test_g2_worker import WorkerFixture
from test_g5_worker import instrument
from test_g55_ops import MLP
from test_g58_ops import _trial


class TestG59Worker(WorkerFixture):
    def setUp(self):
        super().setUp()
        self.g5 = importlib.import_module("g5_worker")
        self.spec = dict(
            g59=True,
            devices=[4, 5, 6, 7],
            rules="2048:2,4096:4",
            linear_backend="triton",
            background=8,
            model="tiny",
            pad_projections=False,
        )
        instrument(self.model)
        self.modules = []
        for block in self.model.model.layers:
            block.mlp = MLP()
            attn = block.self_attn
            self.stack.enter_context(temporary_method(attn.attn, "forward", lambda q, k, v: q))
            self.modules.extend((attn.qkv_proj, attn.o_proj, block.mlp.gate_up_proj, block.mlp.down_proj))

    def test_owner_and_helper_use_local_rows_without_capture(self):
        g5, root = self.g5, self.folder.parent
        g5.save(root / "plan.json", self.spec)
        workers = {device: g5.G5Worker() for device in self.spec["devices"]}
        sequence = []
        for owner, suffix in ((7, 4096), (5, 2048)):
            for arm in ("native", "split", "native_triton", "triton", "n6144"):
                mode = "B1" if arm.startswith("native") else "C"
                sequence.append(
                    dict(_trial(arm), index=len(sequence), owner=owner, suffix=suffix, mode=mode, port=29587)
                )
        self.stack.enter_context(patch.object(g5, "trials", return_value=sequence))
        self.stack.enter_context(patch("g54_probe.layer_zero", side_effect=AssertionError("Unexpected layer probe")))
        self.stack.enter_context(patch("g57_linear.linear_for", return_value=sentinel.n6144))
        for trial in sequence:
            arm = trial["arm"]
            g5.save(root / "current.json", dict(index=trial["index"]))
            route = g5.resolve(g5.topology(self.spec), trial, trial["suffix"])
            for device, worker in workers.items():
                with (
                    self.subTest(arm=arm, device=device, suffix=trial["suffix"]),
                    patch.object(Path, "cwd", return_value=root / f"d{device}"),
                    patch.dict(os.environ, ASCEND_RT_VISIBLE_DEVICES=str(device)),
                    patch("g55_ops.make_linear", side_effect=lambda mod, backend: lambda x: x) as linear,
                ):
                    self.assertEqual(worker._select(), device in route.members)
                    if device not in route.members:
                        continue
                    self.assertEqual(worker._active_spec["g59_trial"], trial)
                    self.assertFalse(g5._reuse_probe(worker._spec))
                    rank = route.rank(device)
                    self.assertEqual(worker._rank, rank)
                    rows = route.shard + (0 if rank else 8)
                    ids = torch.arange(rows)
                    with g5.projections(self.model, worker._active_spec, route, rank) as evidence:
                        self.model(ids, ids)
                    record = dict(mixed_ms=1.0)
                    g5._record_projections(record, worker._spec, evidence)
                    self.assertEqual(set(record), {"mixed_ms", "g59_arm", "g55"})
                    self.assertEqual(record["g59_arm"], arm)
                    selected = trial["operators"]
                    self.assertEqual(
                        record["g55"],
                        dict(
                            backend="triton",
                            operators=selected,
                            gate_impl=trial["gate_impl"],
                            rows=rows,
                            counts={key: CFG.layers if key in selected else 0 for key in MODULES},
                        ),
                    )
                    gate = sentinel.n6144 if arm == "n6144" else "triton"
                    expected = ["triton", "triton", gate] * CFG.layers if selected else []
                    self.assertEqual([call.args[1] for call in linear.call_args_list], expected)
                    self.assertTrue(all("forward" not in vars(mod) for mod in self.modules))
                    worker._g2_done = True

    def test_reject_padding_and_restore_after_projection_failure(self):
        trial = dict(_trial("n6144"), owner=5, suffix=2048, mode="C")
        route = self.g5.resolve(self.g5.topology(self.spec), trial, 2048)
        spec = dict(self.spec, g59_trial=trial)
        with (
            self.assertRaisesRegex(ValueError, "padding"),
            self.g5.projections(self.model, dict(spec, pad_projections=True), route, 1),
        ):
            self.fail("Accepted padding")
        with (
            patch("g55_ops.make_linear", side_effect=RuntimeError("kernel failure")),
            self.assertRaisesRegex(RuntimeError, "kernel failure"),
            self.g5.projections(self.model, spec, route, 1),
        ):
            self.modules[2](torch.ones(route.shard, 8))
        self.assertTrue(all("forward" not in vars(mod) for mod in self.modules))
