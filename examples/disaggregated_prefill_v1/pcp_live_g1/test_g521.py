# SPDX-License-Identifier: Apache-2.0
"""Replay the fixed-width PCP experiment on CPU, including cross-width routing and audit checks."""

import json
import sys
import tempfile
import unittest
from collections import Counter
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import g5_verify
import g59_inputs
import g513_verify
import g518_verify
import g519_window
import g521_verify
import launch_g5
from g5_plan import resolve, save, topology, trial_dir, trials
from g521_plan import AUDITS, ORDERS, projection_settings
from test_g5_verify import _load, _write_rows
from test_g59_inputs import _Characters
from test_g519 import _trace
from test_g520 import simulate as simulate_load
from test_launch_g1 import SHADOW


def simulate(root, spec, trial):
    simulate_load(root, spec, trial)
    route = resolve(topology(spec), trial, trial["suffix"])
    if route.width == 1:
        return
    first = {(6, 7): 1, (4, 5, 6, 7): 3, (4, 5): 6}[route.members]
    folder = trial_dir(root, trial)
    for rank, device in enumerate(route.order):
        path = folder / (f"helper-{device}.json" if rank else "worker.json")
        row = _load(path)
        row["g510"].update(created_trial=first, reused=trial["index"] != first)
        save(path, row)


def _single_token_streams(folder):
    # Give the CPU fixture a 16-gap baseline while preserving the real request clocks.
    rows = [json.loads(line) for line in (folder / "requests.jsonl").read_text().splitlines()]
    for row in rows:
        first, last = row["first_ns"], row["last_ns"]
        if row["turn"] == "bg":
            row["chunks"] = [[first + i, 1] for i in range(32)] + [[last - 95 + i, 1] for i in range(96)]
        elif row["turn"] == "append":
            row["chunks"] = [[first, 1] for _ in range(row["n_tokens"] - 1)] + [[last, 1]]
    _write_rows(folder, rows)


class TestG521(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        stack = ExitStack()
        cls.addClassCleanup(stack.close)
        cls.root = Path(stack.enter_context(tempfile.TemporaryDirectory()))
        args = ["--g521", "--dry-run", "--exp-dir", str(SHADOW), "--model", "/local/qwen", "--out", str(cls.root)]
        with patch.object(sys, "path", sys.path[:]):
            save(cls.root / "plan.json", vars(launch_g5.parse(args)))
        cls.spec = _load(cls.root / "plan.json")
        cls.sequence = trials(cls.spec)
        tokenizer = _Characters.from_file("/local/qwen/tokenizer.json")
        tokenizer.no_padding()
        tokenizer.no_truncation()
        stack.enter_context(patch.object(g59_inputs, "_tokenizer", return_value=tokenizer))
        stack.enter_context(patch.object(g59_inputs, "score", return_value=True))
        for trial in cls.sequence:
            simulate(cls.root, cls.spec, trial)
            if not trial["warmup"] and not trial["prefix_audit"]:
                _single_token_streams(trial_dir(cls.root, trial))
        cls.report = g5_verify.verify(cls.root)

    def test_schedule_and_fixed_membership(self):
        report = self.report
        self.assertEqual(report["status"], "G521_PASS")
        self.assertEqual((report["trials"], report["pcp_trials"], report["groups_closed"]), (215, 163, 3))
        self.assertEqual((report["warmup_trials"], report["timing_trials"], report["audit_trials"]), (20, 144, 48))
        self.assertEqual(Counter(t["arm"] for t in self.sequence), {"native": 52, "split": 163})
        self.assertEqual([t["slot"] for t in self.sequence[-3:]], ["drain"] * 3)
        self.assertEqual((self.spec["background"], self.spec["linear_backend"]), (16, "original"))
        pool = topology(self.spec)
        for index, trial in enumerate(self.sequence):
            owner, suffix, width = trial["owner"], trial["suffix"], trial["g521_width"]
            route = resolve(pool, trial, suffix)
            self.assertEqual((trial["index"], trial["background"]), (index, 16))
            self.assertEqual((route.width, route.shard), (width, suffix // width))
            start = owner // width * width
            self.assertEqual(route.members, tuple(range(start, start + width)))
            self.assertEqual(route.order[0], owner)
            self.assertEqual(set(route.order), set(route.members))
            # Width overrides are per trial. Other experiments still use the static length table.
            self.assertEqual(pool.route(owner, suffix).width, suffix // 1024)

    def test_paired_inputs_and_audit_coverage(self):
        pool = topology(self.spec)
        for owner in self.spec["devices"]:
            cases = [c for c in self.report["cases"] if c["owner"] == owner]
            self.assertEqual(Counter(c["order"] for c in cases), dict.fromkeys(ORDERS.values(), 1))
            for case in cases:
                slots = tuple(case["arms"])
                self.assertEqual(ORDERS[slots[:-2]], case["order"])
                self.assertEqual(slots[-2:], AUDITS)
                self.assertEqual(case["background"], 16)
                if case["suffix"] == 2048:
                    self.assertEqual(set(case["record_offsets"].values()), {512, 1536})
                    self.assertEqual(set(case["shards"]["four1"].values()), {1, 3})
                for slot, arm in case["arms"].items():
                    trial = self.sequence[arm["index"]]
                    for key in ("owner", "suffix", "seed", "iteration"):
                        self.assertEqual(trial[key], case[key])
                    width = 1 if "native" in slot else 2 if "two" in slot else 4
                    self.assertEqual((trial["slot"], trial["g521_width"]), (slot, width))
                    route = resolve(pool, trial, case["suffix"])
                    self.assertEqual((arm["width"], arm["shard"]), (width, route.shard))
                    self.assertEqual(arm["shard_order"], list(route.order))
                    self.assertEqual(case["shard_order"][slot], arm["shard_order"])
                    for turn, offset in case["record_offsets"].items():
                        self.assertEqual(case["shards"][slot][turn], offset // route.shard)
                    self.assertEqual(arm["hot_method"], "native" if width == 1 else "gather")
                    self.assertIs(arm["readback"]["kv_checked"], slot in AUDITS)
                    self.assertIs(arm.get("gather_checked", False), slot in AUDITS)
                    linear = arm["linear"]
                    self.assertEqual((linear["gate_impl"], linear["operators"]), ("original", []))
                    self.assertEqual(len(linear["by_device"]), width)
                    for device, row in linear["by_device"].items():
                        self.assertEqual(row["rows"], case["suffix"] // width + (16 if int(device) == owner else 0))
                        self.assertFalse(any(row["replacements"].values()))
        compact = json.dumps(self.report, allow_nan=False, separators=(",", ":"))
        for private in ("gathered_sha256", "prompt_ids", "output_ids"):
            self.assertNotIn(private, compact)

    def test_timing_excludes_audits_and_pairs_repeats(self):
        for method in ("native", "two", "four"):
            coverage = self.report["coverage"][method]
            self.assertEqual((coverage["timing_trials"], coverage["streams"]), (48, 48 * 16))
        for length in (2048, 4096):
            rows = [c for c in self.report["cases"] if c["suffix"] == length]
            self.assertEqual(len(rows), 12)
            for case in rows:
                for slot, arm in case["arms"].items():
                    if slot in AUDITS:
                        self.assertNotIn("coverage", arm)
                        continue
                    t = arm["timing"]
                    self.assertAlmostEqual(t["warm_plus_ttft_ms"], t["warm_ms"] + t["append_ttft_ms"])
                    self.assertAlmostEqual(t["full_adjusted_tpot_ms"], t["bg_tpot_mean_ms"] - t["bg_pre16_ms"])
            block = self.report["by_length"][str(length)]
            self.assertEqual(len(block["pairs"]), 13)
            self.assertEqual(set(block["timing"]), {"native_vs_two", "native_vs_four", "two_vs_four"})
            for key, metrics in block["timing"].items():
                left, right = key.split("_vs_")
                for name in ("mixed_ms", "append_ttft_ms", "full_adjusted_tpot_ms", "warm_plus_ttft_ms"):
                    self.assertEqual(metrics[name]["n"], 12)
                    self.assertEqual(metrics[name], g513_verify._timing(rows, name, left, right))

    def test_ambiguous_mixed_token_preserves_full_adjusted_tpot(self):
        worker, turns, timing = _trace()
        turns["bg"] = [dict(turns["bg"][0], index=i) for i in range(16)]
        timing.update(warm_ms=7.0, append_ttft_ms=11.5)
        data = (dict(timing=timing), dict(width=2, shard=2048, order=[7, 6]), turns)
        trial = next(t for t in self.sequence if t["slot"] == "two1" and not t["warmup"])
        observe = patch.object(g518_verify, "_observe", return_value=(data, (worker, turns)))
        with observe, patch.object(g519_window, "candidates", return_value=[dict(position=33), dict(position=34)]):
            g521_verify._observe(self.root, self.spec, None, trial, {}, {}, {})
        self.assertIsNone(timing["adjusted_tpot_ms"])
        self.assertAlmostEqual(timing["full_adjusted_tpot_ms"], 8 / 127)
        self.assertEqual(timing["warm_plus_ttft_ms"], 18.5)

    def test_reject_mismatched_width_and_projection(self):
        pool = topology(self.spec)
        two = self.sequence[2]
        with self.assertRaises(ValueError):
            resolve(pool, two, two["suffix"] // 2)
        for fields in (
            dict(g521_width=4),
            dict(g521_width=2.0),
            dict(slot="four1"),
            dict(background=8),
            dict(prefix_audit=True),
            dict(mode="B1"),
            dict(operators=["qkv"]),
            dict(pad_projections=True),
        ):
            trial = dict(two, **fields)
            with self.subTest(fields=fields):
                with self.assertRaises(ValueError):
                    projection_settings(trial)
                with self.assertRaises(ValueError):
                    resolve(pool, trial, trial["suffix"])

    def test_reject_cross_width_receipts(self):
        # Change only a single rank in the first warm-up to detect mismatches before replaying all cases.
        for index, name, section, field, value in (
            (1, "worker", "route", "width", 4),
            (1, "helper-6", "g55", "rows", 1024),
            (3, "worker", "g55", "rows", 2064),
            (3, "helper-6", "g510", "created_trial", 1),
            (3, "helper-4", "g515", "kv_calls", 112),
        ):
            path = trial_dir(self.root, self.sequence[index]) / f"{name}.json"
            original = path.read_bytes()
            row = json.loads(original)
            row[section][field] = value
            try:
                save(path, row)
                with self.subTest(index=index, name=name, field=field), self.assertRaises(ValueError):
                    g5_verify.verify(self.root)
            finally:
                path.write_bytes(original)
