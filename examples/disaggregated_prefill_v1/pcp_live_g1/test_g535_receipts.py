# SPDX-License-Identifier: Apache-2.0
"""Independently check the MoE traffic budget, layer coverage and replay controls on CPU."""

import sys
import tempfile
import unittest
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import g5_verify
import g59_inputs
import g534_verify
from g5_plan import resolve, save, topology, trial_dir, trials
from test_g5_verify import _load
from test_g59_inputs import _Characters
from test_g520 import simulate
from test_g521 import _single_token_streams
from test_g531 import _parse
from test_g534_plan import FLAGS
from test_g534_verify import _standby


def simulate_moe(root, spec, trial):
    """Generate explicit 48-layer BF16 records without using the verifier's model profile."""
    simulate(root, spec, trial)
    folder = trial_dir(root, trial)
    if not trial["warmup"] and not trial["prefix_audit"]:
        _single_token_streams(folder)
    pool = topology(spec)
    route = resolve(pool, trial, trial["suffix"])
    for rank, device in enumerate(route.order):
        path = folder / (f"helper-{device}.json" if rank else "worker.json")
        row = _load(path)
        row["counts"] = [route.shard + (0 if rank else trial["background"])] * 48
        if rank == 0 and route.width > 1:
            row["g512"].update(retained_tensors=96, checked_tensors=96 if trial["prefix_audit"] else 0)
            row["g512"]["transport"].update(
                data_calls=12, data_bytes=768 << 20, verified_layers=48 if trial["prefix_audit"] else 0
            )
        if route.width > 1:
            # At 4096 tokens each D contributes 96 MiB of KV. The owner broadcasts
            # 32 KiB of IDs and the last rank returns one 4096-byte BF16 row.
            row.update(
                calls=194,
                tx_bytes=(96 << 20) + (32768 if rank == 0 else 4096 if rank == 3 else 0),
                rx_bytes=(288 << 20) + (0 if rank == 0 else 32768) + (0 if rank == 3 else 4096),
            )
            row["g515"].update(layers=48, kv_calls=48, kv_syncs=96)
        save(path, row)
    if trial["prepare_only"]:
        _standby(folder, spec, trial)
        folder = folder / "prepare"
        for path in [folder / "worker.json", *folder.glob("helper-*.json")]:
            row = _load(path)
            row["transport"].update(data_calls=12, data_bytes=768 << 20)
            row["warm_calls"] = 15
            if row["rank"]:
                row["retained_layers"] = 48
            save(path, row)
    for path in folder.glob("warm-*.json"):
        row = _load(path)
        row["transport"].update(data_calls=12, data_bytes=768 << 20)
        save(path, row)


class TestG535Receipts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        stack = ExitStack()
        cls.addClassCleanup(stack.close)
        cls.root = Path(stack.enter_context(tempfile.TemporaryDirectory()))
        with patch.object(sys, "path", sys.path[:]):
            save(cls.root / "plan.json", vars(_parse(cls.root, *FLAGS)))
        spec = _load(cls.root / "plan.json")
        cls.pool = topology(spec)
        cls.spec = dict(spec, g535_moe=True, g535_smoke=True)
        tokenizer = _Characters.from_file("/local/qwen/tokenizer.json")
        tokenizer.no_padding()
        tokenizer.no_truncation()
        stack.enter_context(patch.object(g59_inputs, "_tokenizer", return_value=tokenizer))
        stack.enter_context(patch.object(g59_inputs, "score", return_value=True))
        cls.jobs = {}
        for trial in trials(cls.spec):
            slot = trial["slot"]
            if slot in ("native1", "warm1", "pcp1", "audit") and not trial["warmup"] and slot not in cls.jobs:
                cls.jobs[slot] = trial
                simulate_moe(cls.root, cls.spec, trial)

    def observe(self, slot, *, dense=False):
        trial = self.jobs[slot]
        spec = self.spec
        if dense:
            spec, trial = dict(spec, g535_moe=False, g535_smoke=False), dict(trial, g535_moe=False)
        task = g59_inputs.for_run(spec, trial["seed"], trial["suffix"])
        group = self.pool.route(trial["owner"], trial["suffix"])
        data, _ = g534_verify._observe(self.root, spec, self.pool, trial, {}, {group.members: 1}, task)
        return data[0]

    def test_all_paths(self):
        local = self.observe("native1")
        standby = self.observe("warm1")
        self.assertEqual((local["width"], standby["width"]), (1, 1))
        self.assertEqual(standby["preparation"]["hot_calls"], 0)
        self.assertEqual(standby["preparation"]["transport"]["data_calls"], 12)
        for slot, checked in (("pcp1", 0), ("audit", 96)):
            result = self.observe(slot)
            self.assertEqual(result["transport"]["data_bytes"], 768 << 20)
            self.assertEqual(result["readback"]["retained_tensors"], 96)
            self.assertEqual(result["readback"]["checked_tensors"], checked)
            self.assertEqual(len(result["exchange_by_device"]), 4)
            for row in result["exchange_by_device"].values():
                self.assertEqual((row["layers"], row["kv_calls"], row["kv_syncs"]), (48, 48, 96))

    def test_dense_archives_cannot_accept_moe_records(self):
        for slot in self.jobs:
            with self.subTest(slot=slot), self.assertRaises(ValueError):
                self.observe(slot, dense=True)

    def test_reject_mismatched_model_selectors(self):
        for selector in (False, 1):
            t = dict(self.jobs["pcp1"], g535_moe=selector)
            with self.subTest(selector=selector), self.assertRaisesRegex(ValueError, "model selection"):
                g5_verify.verify_trial(self.root, self.spec, t)

    def test_reject_dense_counts_and_truncated_receipts(self):
        for slot, name, fields, value in (
            ("native1", "worker", "counts", [4100] * 28),
            ("warm1", "prepare/worker", "warm_calls", 10),
            ("warm1", "prepare/helper", "retained_layers", 28),
            ("warm1", "prepare/helper", "transport.data_bytes", 896 << 20),
            ("pcp1", "worker", "g512.retained_tensors", 56),
            ("pcp1", "helper", "counts", [1024] * 28),
            ("pcp1", "helper", "tx_bytes", 112 << 20),
            ("pcp1", "worker", "rx_bytes", (336 << 20) + 4096),
            ("pcp1", "helper", "g515.kv_syncs", 56),
            ("pcp1", "worker", "g515.kv_calls", 28),
            ("audit", "worker", "g512.checked_tensors", 56),
            ("audit", "worker", "g512.transport.verified_layers", 28),
            ("audit", "worker", "g512.transport.data_calls", 7),
            ("audit", "warm", "transport.data_bytes", 896 << 20),
        ):
            t = self.jobs[slot]
            helper = self.pool.route(t["owner"], t["suffix"]).order[1]
            if name.endswith(("helper", "warm")):
                name += f"-{helper}"
            path = trial_dir(self.root, t) / f"{name}.json"
            original = path.read_bytes()
            with self.subTest(slot=slot, name=name, fields=fields):
                row = current = _load(path)
                *parents, key = fields.split(".")
                for field in parents:
                    current = current[field]
                current[key] = value
                save(path, row)
                try:
                    with self.assertRaises(ValueError):
                        self.observe(slot)
                finally:
                    path.write_bytes(original)
