# SPDX-License-Identifier: Apache-2.0
"""Replay early and deferred four-way prefix transfers against the same local control on CPU."""

import json
import sys
import tempfile
import unittest
from collections import Counter
from contextlib import ExitStack
from itertools import permutations
from pathlib import Path
from statistics import median
from unittest.mock import patch

import g5_verify
import g59_inputs
import launch_g5
from g5_plan import resolve, save, topology, trial_dir, trials
from test_g5_verify import _load
from test_g59_inputs import _Characters
from test_g521 import _single_token_streams
from test_g521 import simulate as simulate_width
from test_launch_g1 import SHADOW

LENGTHS = (2048, 3072, 4096)
AUDITS = ("audit_early", "audit_late")


def _defer(worker):
    """Fit the transfer and its nested timers inside the simulated worker's actual append window."""
    trace, clocks = worker["g512"], worker["g516"]
    entry, mixed = clocks["worker_entry_ns"], clocks["mixed_start_ns"]
    margin = (mixed - entry) // 4
    start, end = entry + margin, mixed - margin
    scale = (end - start) / (trace["warm_end_ns"] - trace["warm_start_ns"])
    trace.update(warm_start_ns=start, warm_end_ns=end)
    for section in (trace["prefix"], trace["transport"]):
        for key in section:
            if key.endswith("_ms"):
                section[key] *= scale
    return scale


def simulate(root, spec, trial):
    simulate_width(root, spec, trial)
    folder = trial_dir(root, trial)
    phase = trial["prefix_phase"]
    worker = _load(folder / "worker.json")
    worker["g512"]["prefix_phase"] = phase
    scale = _defer(worker) if phase == "append" else 1
    if phase != "native":
        worker["g510"].update(created_trial=1, reused=trial["index"] != 1)
    save(folder / "worker.json", worker)
    entry = _load(folder / "entry.json")
    entry["g512"] = worker["g512"]
    save(folder / "entry.json", entry)
    for name in ("warm", "open", "warm-*", "join-*", "helper-*"):
        for path in folder.glob(f"{name}.json"):
            row = _load(path)
            row["prefix_phase"] = phase
            if name == "helper-*":
                row["g510"].update(created_trial=1, reused=trial["index"] != 1)
            if name == "warm-*":
                for key in ("first_collective_ms", "collective_ms"):
                    row["transport"][key] *= scale
            save(path, row)


class TestG524(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        stack = ExitStack()
        cls.addClassCleanup(stack.close)
        cls.root = Path(stack.enter_context(tempfile.TemporaryDirectory()))
        args = ["--g524", "--dry-run", "--exp-dir", str(SHADOW), "--model", "/local/qwen", "--out", str(cls.root)]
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

    def test_static_group_and_phase_schedule(self):
        r = self.report
        self.assertEqual(r["status"], "G524_PASS")
        self.assertEqual((r["trials"], r["pcp_trials"], r["groups_closed"], r["drain_trials"]), (319, 241, 1, 1))
        self.assertEqual((r["warmup_trials"], r["timing_trials"], r["audit_trials"]), (30, 216, 72))
        self.assertEqual(
            (self.spec["background"], self.spec["seed"], self.spec["linear_backend"]), (16, 19886, "original")
        )
        self.assertEqual(tuple(self.spec["lengths"]), LENGTHS)
        self.assertEqual(Counter(t["prefix_phase"] for t in self.sequence), {"native": 78, "prime": 121, "append": 120})
        self.assertEqual(self.sequence[-1]["slot"], "drain")
        pool = topology(self.spec)
        for trial in self.sequence:
            slot, owner = trial["slot"], trial["owner"]
            phase = "native" if slot.startswith("native") else "append" if "late" in slot else "prime"
            self.assertEqual(trial["prefix_phase"], phase)
            route = resolve(pool, trial, trial["suffix"])
            self.assertEqual(route.members, (owner,) if phase == "native" else (4, 5, 6, 7))
            self.assertEqual(route.order[0], owner)
            self.assertEqual(route.shard, trial["suffix"] // route.width)

    def test_mirrored_replays_and_separate_audits(self):
        for owner in (4, 7):
            rows = [c for c in self.report["cases"] if c["owner"] == owner]
            sequences = [tuple(c["suffix"] for c in rows if c["iteration"] == i) for i in range(1, 7)]
            self.assertCountEqual(sequences, permutations(LENGTHS))
            for length in LENGTHS:
                selected = [c for c in rows if c["suffix"] == length]
                orders = []
                for case in selected:
                    slots = tuple(case["arms"])
                    methods = tuple(s[:-1] for s in slots[:3])
                    orders.append(methods)
                    self.assertEqual(slots[:3], tuple(m + "1" for m in methods))
                    self.assertEqual(slots[3:6], tuple(m + "2" for m in reversed(methods)))
                    self.assertEqual(slots[6:], AUDITS)
                    for slot, arm in case["arms"].items():
                        self.assertIs(arm["readback"]["kv_checked"], slot in AUDITS)
                        self.assertIs(arm.get("gather_checked", False), slot in AUDITS)
                        self.assertEqual(arm["linear"]["operators"], [])
                self.assertCountEqual(orders, permutations(("native", "early", "late")))

    def test_prefix_charged_once_per_matched_input(self):
        for length in LENGTHS:
            timing = self.report["by_length"][str(length)]["timing"]
            self.assertEqual(set(timing), {"native_vs_early", "native_vs_late", "early_vs_late"})
            budgets = []
            for case in self.report["cases"]:
                if case["suffix"] != length:
                    continue
                values = {}
                for slot, arm in case["arms"].items():
                    t = arm["timing"]
                    deferred = t["warm_ms"] if "late" in slot else 0
                    self.assertAlmostEqual(t["deferred_prefix_ms"], deferred)
                    self.assertAlmostEqual(
                        t["worker_before_mixed_excluding_prefix_ms"], t["worker_to_mixed_ms"] - deferred
                    )
                    budget = t["append_ttft_ms"] if "late" in slot else t["append_ttft_ms"] + t["warm_ms"]
                    self.assertAlmostEqual(t["prefix_budget_ms"], budget)
                    values[slot] = budget
                budgets.append(values)
            for key, metrics in timing.items():
                left, right = key.split("_vs_")
                deltas = [(v[right + "1"] + v[right + "2"]) / 2 - (v[left + "1"] + v[left + "2"]) / 2 for v in budgets]
                self.assertEqual(metrics["prefix_budget_ms"]["n"], 12)
                self.assertAlmostEqual(metrics["prefix_budget_ms"]["median_delta"], median(deltas))

    def test_reject_wrong_phase_on_any_rank(self):
        trial = next(t for t in self.sequence if t["slot"] == "late1")
        folder = trial_dir(self.root, trial)
        peer = resolve(topology(self.spec), trial, trial["suffix"]).order[1]
        for name in ("worker", "entry", "warm", "open", f"join-{peer}", f"warm-{peer}", f"helper-{peer}"):
            path = folder / f"{name}.json"
            original = path.read_bytes()
            try:
                row = json.loads(original)
                row.get("g512", row)["prefix_phase"] = "prime"
                save(path, row)
                with self.subTest(name=name), self.assertRaises(ValueError):
                    g5_verify.verify(self.root)
            finally:
                path.write_bytes(original)

    def test_reject_inconsistent_entry_clock(self):
        trial = next(t for t in self.sequence if t["slot"] == "late1")
        path = trial_dir(self.root, trial) / "entry.json"
        original = path.read_bytes()
        try:
            row = json.loads(original)
            row["g512"]["warm_start_ns"] += 1
            save(path, row)
            with self.assertRaisesRegex(ValueError, "timestamps"):
                g5_verify.verify(self.root)
        finally:
            path.write_bytes(original)

    def test_reject_deferred_prefix_outside_worker_window(self):
        trial = next(t for t in self.sequence if t["slot"] == "late1")
        folder = trial_dir(self.root, trial)
        paths = [folder / "worker.json", folder / "entry.json"]
        originals = {path: path.read_bytes() for path in paths}
        clocks = _load(paths[0])["g516"]
        for boundary in ("worker_entry_ns", "mixed_start_ns"):
            try:
                for path, original in originals.items():
                    row = json.loads(original)
                    trace = row["g512"]
                    duration = trace["warm_end_ns"] - trace["warm_start_ns"]
                    start = clocks[boundary] - (1 if boundary == "worker_entry_ns" else duration - 1)
                    trace.update(warm_start_ns=start, warm_end_ns=start + duration)
                    save(path, row)
                with self.subTest(boundary=boundary), self.assertRaises(ValueError):
                    g5_verify.verify(self.root)
            finally:
                for path, original in originals.items():
                    path.write_bytes(original)
