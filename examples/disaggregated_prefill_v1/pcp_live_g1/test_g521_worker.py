# SPDX-License-Identifier: Apache-2.0
"""Exercise owner and helper records when a resident worker changes PCP width at fixed load."""

import importlib
import os
import sys
from pathlib import Path
from unittest.mock import Mock, patch

import g5_plan
import g55_ops
import g55_verify
import launch_g5
from g55_plan import MODULES
from g515_verify import check_settings
from test_g2_worker import WorkerFixture
from test_launch_g1 import SHADOW


class TestG521Worker(WorkerFixture):
    def setUp(self):
        super().setUp()
        self.g5 = importlib.import_module("g5_worker")

    def _plan(self, option):
        args = [option, "--dry-run", "--exp-dir", str(SHADOW), "--model", "/local/qwen", "--out", str(self.folder)]
        with patch.object(sys, "path", sys.path[:]):
            self.spec = vars(launch_g5.parse(args))
        self.pool = g5_plan.topology(self.spec)
        self.sequence = g5_plan.trials(self.spec)

    def test_width_switch_and_per_device_receipts(self):
        self._plan("--g521")
        self._check_width_switch(2048, {(7, 4096), (5, 2048), (4, 4096), (6, 2048)})

    def test_same_owner_switches_length_with_both_widths(self):
        self._plan("--g523")
        self._check_width_switch(3072, {(d, n) for d in (7, 4) for n in (2048, 3072, 4096)})

    def _check_width_switch(self, stale_suffix, expected):
        root = self.folder.parent
        g5_plan.save(root / "plan.json", self.spec)
        workers = {d: self.g5.G5Worker() for d in self.spec["devices"]}
        layouts = set()
        with patch.object(g55_ops, "make_linear") as replace:
            for trial in self.sequence:
                g5_plan.save(root / "current.json", dict(index=trial["index"]))
                folder = g5_plan.trial_dir(root, trial)
                folder.mkdir()
                route = g5_plan.resolve(self.pool, trial, trial["suffix"])
                width, suffix = trial["g521_width"], trial["suffix"]
                local = width == 1
                audit = trial["slot"] in ("audit_two", "audit_four", "drain")
                layouts.add((route.owner, suffix, width))
                for device, worker in workers.items():
                    with (
                        self.subTest(slot=trial["slot"], suffix=suffix, device=device),
                        patch.object(Path, "cwd", return_value=root / f"d{device}"),
                        patch.dict(os.environ, ASCEND_RT_VISIBLE_DEVICES=str(device)),
                    ):
                        if device not in route.members:
                            self.assertFalse(worker._select())
                            continue
                        self.assertTrue(worker._select())
                        rank = route.order.index(device)
                        self.assertEqual(worker._rank, rank)
                        self.assertEqual(worker._route, route)
                        self.assertEqual(worker._route.shard, suffix // width)
                        self.assertEqual(worker._cfg.half * 2, suffix)
                        self.assertEqual(worker._g2_plan["background"], 16)
                        hot, prefix = worker._hot_options(), worker._prefix_options()
                        self.assertEqual(
                            hot, dict(hot_method="native" if local else "gather", poll_ms=0 if local else 1)
                        )
                        self.assertEqual(
                            prefix, dict(prefix_method="native" if local else "packed", prefix_audit=audit)
                        )
                        check_settings(trial, {**hot, **prefix}, widths=True)
                        if not local:
                            wire = Mock()
                            worker._configure_hot(wire, hot, prefix)
                            wire.configure_hot.assert_called_once_with("gather", audit=audit)
                        with self.g5.projections(self.model, worker._active_spec, worker._route, rank) as evidence:
                            record = {}
                            self.g5._record_projections(record, worker._spec, evidence)
                        self.assertEqual(record["g59_arm"], "native" if local else "split")
                        self.assertEqual(
                            record["g55"],
                            dict(
                                backend="original",
                                operators=[],
                                gate_impl="original",
                                rows=suffix // width + (0 if rank else 16),
                                counts=dict.fromkeys(MODULES, 0),
                            ),
                        )
                        g5_plan.save(folder / (f"helper-{device}.json" if rank else "worker.json"), record)
                        worker._g2_done = True
                g55_verify._operator_receipts(root, self.spec, trial, self.pool)
            replace.assert_not_called()
        self.assertEqual(layouts, {(d, n, w) for d, n in expected for w in (1, 2, 4)})
        # A stale 1024-row receipt from the 4096-token run must fail even on the same group.
        trial = next(t for t in self.sequence if t["slot"] == "four1" and t["suffix"] == stale_suffix)
        route = g5_plan.resolve(self.pool, trial, stale_suffix)
        folder = g5_plan.trial_dir(root, trial)
        path = folder / f"helper-{route.order[1]}.json"
        record = self.g5.read(folder, path.stem)
        for change in (dict(g55=dict(record["g55"], rows=1024)), dict(g59_arm="native")):
            g5_plan.save(path, dict(record, **change))
            with self.subTest(change=change), self.assertRaises(ValueError):
                g55_verify._operator_receipts(root, self.spec, trial, self.pool)

    def test_reject_stale_owner_or_length_at_fixed_width(self):
        self._plan("--g523")
        worker = self.g5.G5Worker()
        worker._spec, worker._index = self.spec, 0
        rows = [t for t in self.sequence if t["slot"] == "four1"]
        trial = next(t for t in rows if t["suffix"] == 3072 and t["owner"] == 7)
        worker._trials = [trial]
        for owner, suffix in ((7, 2048), (7, 4096), (4, 3072)):
            stale = next(t for t in rows if t["suffix"] == suffix and t["owner"] == owner)
            worker._route = g5_plan.resolve(self.pool, stale, suffix)
            with self.subTest(owner=owner, suffix=suffix), self.assertRaisesRegex(ValueError, "append length"):
                worker._hot_options()

    def test_reject_stale_group_or_invalid_settings(self):
        self._plan("--g521")
        worker = self.g5.G5Worker()
        worker._spec, worker._index = self.spec, 0
        for slot, change in (
            ("two1", dict(background=4)),
            ("four2", dict(arm="n6144")),
            ("two1", dict(operators=["qkv"])),
            ("four1", dict(poll_ms=True)),
            ("two2", dict(hot_method="layer")),
            ("audit_two", dict(prefix_audit=False)),
            ("audit_four", dict(prefix_method="native")),
            ("drain", dict(check="no_readback")),
        ):
            trial = next(t for t in self.sequence if t["slot"] == slot)
            worker._route = g5_plan.resolve(self.pool, trial, trial["suffix"])
            worker._trials = [dict(trial, **change)]
            with self.subTest(slot=slot, change=change), self.assertRaises(ValueError):
                worker._hot_options()
                worker._prefix_options()
        two = next(t for t in self.sequence if t["slot"] == "two1")
        four = next(t for t in self.sequence if t["slot"] == "four1" and t["suffix"] == two["suffix"])
        worker._route = g5_plan.resolve(self.pool, two, two["suffix"])
        worker._trials = [four]
        with self.assertRaisesRegex(ValueError, "group width"):
            worker._hot_options()
