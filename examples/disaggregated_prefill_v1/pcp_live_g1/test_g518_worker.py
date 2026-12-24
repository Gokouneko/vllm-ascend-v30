# SPDX-License-Identifier: Apache-2.0
"""Check that both PCP projection policies use the same AllGather route and release every binding."""

import importlib
import os
import sys
from pathlib import Path
from unittest.mock import Mock, patch, sentinel

import g5_plan
import launch_g5
import torch
from g1_split import temporary_method
from g55_plan import MODULES
from test_g2_worker import WorkerFixture
from test_g5_worker import instrument
from test_g55_ops import MLP
from test_launch_g1 import SHADOW

ARMS = dict(
    native1="native",
    native2="native",
    stock1="split",
    stock2="split",
    tuned1="n6144",
    tuned2="n6144",
    audit_stock="split",
    audit_tuned="n6144",
    drain="n6144",
)


class TestG518Worker(WorkerFixture):
    def setUp(self):
        super().setUp()
        self.g5 = importlib.import_module("g5_worker")
        args = ["--g518", "--dry-run", "--exp-dir", str(SHADOW), "--model", "/local/qwen", "--out", str(self.folder)]
        with patch.object(sys, "path", sys.path[:]):
            self.spec = vars(launch_g5.parse(args))
        self.pool = g5_plan.topology(self.spec)
        self.sequence = g5_plan.trials(self.spec)

    def worker_for(self, trial):
        worker = self.g5.G5Worker()
        worker._spec = self.spec
        worker._trials, worker._index = [trial], 0
        worker._route = g5_plan.resolve(self.pool, trial, trial["suffix"])
        return worker

    def test_same_wire_and_separate_audits(self):
        self.assertEqual({trial["slot"] for trial in self.sequence}, set(ARMS))
        for trial in self.sequence:
            slot = trial["slot"]
            native = ARMS[slot] == "native"
            audit = slot in ("audit_stock", "audit_tuned", "drain")
            with self.subTest(slot=slot, index=trial["index"]):
                self.assertEqual(trial["arm"], ARMS[slot])
                worker = self.worker_for(trial)
                self.assertEqual(worker._route.width, 1 if native else trial["suffix"] // 1024)
                hot, prefix = worker._hot_options(), worker._prefix_options()
                self.assertEqual(hot, dict(hot_method="native" if native else "gather", poll_ms=0 if native else 1))
                self.assertEqual(prefix, dict(prefix_method="native" if native else "packed", prefix_audit=audit))
                if not native:
                    wire = Mock()
                    worker._configure_hot(wire, hot, prefix)
                    wire.configure_hot.assert_called_once_with("gather", audit=audit)

    def test_reject_mislabeled_operators_before_communication(self):
        for slot, changed in (
            ("native1", dict(arm="split")),
            ("stock1", dict(arm="native")),
            ("stock2", dict(operators=["qkv"])),
            ("stock2", dict(pad_projections=True)),
            ("tuned1", dict(gate_impl="original")),
            ("tuned1", dict(projections=["qkv"])),
            ("tuned2", dict(hot_method="layer")),
            ("audit_stock", dict(arm="n6144", operators=["qkv", "out", "gate"], gate_impl="n6144")),
            ("audit_tuned", dict(arm="split", operators=[], gate_impl="original")),
            ("audit_stock", dict(prefix_audit=False, check="no_readback")),
        ):
            trial = next(t for t in self.sequence if t["slot"] == slot)
            with self.subTest(slot=slot, changed=changed), self.assertRaises(ValueError):
                self.worker_for(dict(trial, **changed))._hot_options()

    def test_live_plan_uses_scoped_bindings_on_owner_and_helpers(self):
        root = self.folder.parent
        g5_plan.save(root / "plan.json", self.spec)
        workers = {d: self.g5.G5Worker() for d in self.spec["devices"]}
        instrument(self.model)
        modules = []
        for layer in self.model.model.layers:
            attn = layer.self_attn
            layer.mlp = MLP()
            self.stack.enter_context(temporary_method(attn.attn, "forward", lambda q, k, v: q))
            modules.append((attn.qkv_proj, attn.o_proj, layer.mlp.gate_up_proj, layer.mlp.down_proj))

        # Reuse each worker across all paths for one complete mirrored block per owner.
        for trial in self.sequence:
            if trial["iteration"] != 1:
                continue
            g5_plan.save(root / "current.json", dict(index=trial["index"]))
            route = g5_plan.resolve(self.pool, trial, trial["suffix"])
            for rank, device in enumerate(route.order):
                worker = workers[device]
                with (
                    self.subTest(slot=trial["slot"], device=device, owner=route.owner),
                    patch.object(Path, "cwd", return_value=root / f"d{device}"),
                    patch.dict(os.environ, ASCEND_RT_VISIBLE_DEVICES=str(device)),
                    patch("g57_linear.linear_for", return_value=sentinel.n6144) as factory,
                    patch("g55_ops.make_linear", side_effect=lambda module, backend: lambda x: x) as linear,
                ):
                    self.assertTrue(worker._select())
                    self.assertEqual(worker._active_spec["g59_trial"], trial)
                    rows = route.shard + (0 if rank else 8)
                    ids = torch.arange(rows)
                    with self.g5.projections(self.model, worker._active_spec, route, rank) as receipt:
                        self.model(ids, ids)
                    record = {}
                    self.g5._record_projections(record, worker._active_spec, receipt)
                    self.assertEqual(record, receipt)
                    arm = ARMS[trial["slot"]]
                    selected = ["qkv", "out", "gate"] if arm == "n6144" else []
                    self.assertEqual(receipt["g59_arm"], arm)
                    self.assertEqual(receipt["g55"]["gate_impl"], "n6144" if selected else "original")
                    self.assertEqual(receipt["g55"]["rows"], rows)
                    self.assertEqual(receipt["g55"]["operators"], selected)
                    counts = {key: len(modules) if key in selected else 0 for key in MODULES}
                    self.assertEqual(receipt["g55"]["counts"], counts)
                    expected = []
                    if selected:
                        factory.assert_called_once_with("n6144")
                        for qkv, out, gate, _ in modules:
                            expected.extend([(qkv, "triton"), (out, "triton"), (gate, sentinel.n6144)])
                    else:
                        factory.assert_not_called()
                    self.assertEqual([call.args for call in linear.call_args_list], expected)
                    for block in modules:
                        for module in block:
                            self.assertNotIn("forward", vars(module))
                    worker._g2_done = True
