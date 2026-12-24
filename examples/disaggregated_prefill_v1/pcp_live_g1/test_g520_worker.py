# SPDX-License-Identifier: Apache-2.0
"""Check the resident G5.20 worker when the number of owner decodes changes between trials."""

import importlib
import io
import os
import sys
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import g5_plan
import g55_check
import g55_ops
import launch_g5
import torch
from g55_plan import MODULES
from test_g2_worker import WorkerFixture
from test_launch_g1 import SHADOW


class TestG520Worker(WorkerFixture):
    def setUp(self):
        super().setUp()
        self.g5 = importlib.import_module("g5_worker")
        args = ["--g520", "--dry-run", "--exp-dir", str(SHADOW), "--model", "/local/qwen", "--out", str(self.folder)]
        with patch.object(sys, "path", sys.path[:]):
            self.spec = vars(launch_g5.parse(args))
        self.pool = g5_plan.topology(self.spec)
        self.sequence = g5_plan.trials(self.spec)

    def test_worker_switches_load_without_patching_projections(self):
        root = self.folder.parent
        g5_plan.save(root / "plan.json", self.spec)
        workers = {d: self.g5.G5Worker() for d in self.spec["devices"]}
        seen = set()
        with patch.object(g55_ops, "make_linear") as replace:
            for trial in self.sequence:
                g5_plan.save(root / "current.json", dict(index=trial["index"]))
                route = g5_plan.resolve(self.pool, trial, trial["suffix"])
                n, slot = trial["background"], trial["slot"]
                local = slot in ("native1", "native2")
                audit = slot in ("audit", "drain")
                for rank, device in enumerate(route.order):
                    worker = workers[device]
                    with (
                        self.subTest(index=trial["index"], device=device),
                        patch.object(Path, "cwd", return_value=root / f"d{device}"),
                        patch.dict(os.environ, ASCEND_RT_VISIBLE_DEVICES=str(device)),
                    ):
                        self.assertTrue(worker._select())
                        self.assertIsNone(worker._spec["background"])
                        self.assertEqual(worker._active_spec["background"], n)
                        self.assertEqual(worker._g2_plan["background"], n)
                        self.assertEqual(worker._active_spec["g59_trial"], trial)
                        seen.add((n, local, rank == 0))
                        hot, prefix = worker._hot_options(), worker._prefix_options()
                        self.assertEqual(
                            hot, dict(hot_method="native" if local else "gather", poll_ms=0 if local else 1)
                        )
                        self.assertEqual(
                            prefix, dict(prefix_method="native" if local else "packed", prefix_audit=audit)
                        )
                        if not local:
                            wire = Mock()
                            worker._configure_hot(wire, hot, prefix)
                            wire.configure_hot.assert_called_once_with("gather", audit=audit)
                        with self.g5.projections(self.model, worker._active_spec, route, rank) as evidence:
                            record = {}
                            self.g5._record_projections(record, worker._spec, evidence)
                        self.assertEqual(record["g59_arm"], "native" if local else "split")
                        expected_rows = (trial["suffix"] if local else 1024) + (0 if rank else n)
                        self.assertEqual(
                            record["g55"],
                            dict(
                                backend="original",
                                operators=[],
                                gate_impl="original",
                                rows=expected_rows,
                                counts=dict.fromkeys(MODULES, 0),
                            ),
                        )
                        worker._g2_done = True
            replace.assert_not_called()
        self.assertEqual(
            seen,
            {
                (n, local, owner)
                for n in (4, 16)
                for local in (False, True)
                for owner in (False, True)
                if owner or not local
            },
        )

    def test_invalid_operator_or_load_rejected_before_communication(self):
        trial = next(t for t in self.sequence if t["slot"] == "pcp1")
        worker = self.g5.G5Worker()
        worker._spec, worker._index = self.spec, 0
        worker._route = g5_plan.resolve(self.pool, trial, trial["suffix"])
        for change in (
            dict(arm="n6144"),
            dict(operators=["qkv"]),
            dict(projections=["gate"]),
            dict(gate_impl="n6144"),
            dict(pad_projections=True),
        ):
            bad = dict(trial, **change)
            worker._trials = [bad]
            with self.subTest(change=change), self.assertRaises(ValueError):
                worker._hot_options()
            with (
                self.subTest(change=change),
                self.assertRaises(ValueError),
                g55_ops.operators(self.model, bad, "original", 1024, g58=True),
            ):
                pass
        for change in (dict(background=8), dict(hot_method="layer"), dict(slot="audit"), dict(poll_ms=True)):
            worker._trials = [dict(trial, **change)]
            with self.subTest(change=change), self.assertRaises(ValueError):
                worker._hot_options()


class TestOriginalPreflight(unittest.TestCase):
    ARGS = ["g55_check.py", "--model", "/local/qwen", "--linear-backend", "original"]

    def test_hccl_and_global_mode_without_kernel_loading(self):
        envs = SimpleNamespace(VLLM_BATCH_INVARIANT=False)
        modules = {"torch_npu": Mock(), "vllm": SimpleNamespace(envs=envs), "vllm.envs": envs}
        with (
            patch.dict(sys.modules, modules),
            patch.object(sys, "argv", self.ARGS + ["--check-all-gather"]),
            patch.object(torch, "npu", create=True) as npu,
            patch("g517_link.preflight") as gather,
            patch.object(g55_check, "load_backend") as backend,
            redirect_stdout(io.StringIO()),
        ):
            g55_check.main()
            npu.set_device.assert_called_once_with(0)
            gather.assert_called_once_with()
            backend.assert_not_called()
            envs.VLLM_BATCH_INVARIANT = True
            with self.assertRaisesRegex(ValueError, "global batch invariance"):
                g55_check.main()
            gather.assert_called_once_with()

    def test_original_preflight_rejects_kernel_options_or_missing_hccl(self):
        for extra in ([], ["--check-all-gather", "--g58"], ["--check-all-gather", "--tile-k", "64"]):
            with (
                self.subTest(extra=extra),
                patch.object(sys, "argv", self.ARGS + extra),
                redirect_stderr(io.StringIO()),
                self.assertRaises(SystemExit),
            ):
                g55_check.main()
