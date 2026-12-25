# SPDX-License-Identifier: Apache-2.0
"""Replay the mixed-load PCP experiment on CPU and check the two independent estimates."""

import asyncio
import json
import sys
import tempfile
import unittest
from argparse import Namespace
from collections import Counter
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import g5_verify
import g59_inputs
import g513_verify
import g518_verify
import g520_verify
import launch_g5
from g5_plan import resolve, save, topology, trial_dir, trials
from g513_plan import ABBA, BAAB
from test_g5_verify import _load
from test_g59_inputs import _Characters
from test_g518 import simulate as simulate_gather
from test_g519 import _trace
from test_launch_g1 import SHADOW


def simulate(root, spec, trial):
    background = trial["background"]
    simulate_gather(root, dict(spec, background=background), trial)
    route = resolve(topology(spec), trial, trial["suffix"])
    folder = trial_dir(root, trial)
    for rank, device in enumerate(route.order):
        path = folder / (f"helper-{device}.json" if rank else "worker.json")
        row = _load(path)
        # The G5.18 fixture assumes eight streams and a Triton preflight.
        row["g55"].update(backend="original", rows=route.shard + (0 if rank else background))
        if route.width > 1:
            first = {(4, 5, 6, 7): 1, (4, 5): 4, (6, 7): 10}[route.members]
            row["g510"].update(created_trial=first, reused=trial["index"] != first)
        save(path, row)


class TestG520Client(unittest.TestCase):
    def test_request_uses_trial_load_for_native_and_pcp(self):
        with tempfile.TemporaryDirectory() as temp, patch.object(sys, "path", sys.path[:]):
            root = Path(temp)
            args = ["--g520", "--dry-run", "--exp-dir", str(SHADOW), "--model", "/local/qwen", "--out", temp]
            parsed = launch_g5.parse(args)
            pool = topology(vars(parsed))
            seq = trials(vars(parsed))
            with patch.object(launch_g5, "wake"), patch.object(launch_g5.g2_client, "benchmark") as bench:
                for i in (24, 25, 29, 30):
                    t = seq[i]
                    route = resolve(pool, t, t["suffix"])
                    folder = trial_dir(root, t)
                    folder.mkdir()
                    for device in route.order[1:]:
                        (folder / f"join-{device}.json").touch()
                    asyncio.run(launch_g5.execute_trial(parsed, t, route, folder))
                    client, mode, _ = bench.await_args.args
                    self.assertIsInstance(client, Namespace)
                    self.assertEqual((client.background, client.seed, mode), (t["background"], t["seed"], t["mode"]))
                    self.assertIsNone(parsed.background)
                self.assertEqual([call.args[0].background for call in bench.await_args_list], [4, 4, 16, 16])


class TestG520(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        stack = ExitStack()
        cls.addClassCleanup(stack.close)
        cls.root = Path(stack.enter_context(tempfile.TemporaryDirectory()))
        args = ["--g520", "--dry-run", "--exp-dir", str(SHADOW), "--model", "/local/qwen", "--out", str(cls.root)]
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
        cls.report = g5_verify.verify(cls.root)

    def test_default_projections_and_shared_groups(self):
        self.assertIsNone(self.spec["background"])
        self.assertEqual(self.spec["linear_backend"], "original")
        self.assertEqual(self.report["status"], "G520_PASS")
        self.assertEqual(
            (self.report["trials"], self.report["pcp_trials"], self.report["groups_closed"]), (267, 163, 3)
        )
        self.assertEqual(
            (self.report["warmup_trials"], self.report["timing_trials"], self.report["audit_trials"]), (24, 192, 48)
        )
        self.assertEqual(Counter(t["arm"] for t in self.sequence), {"native": 104, "split": 163})
        self.assertEqual(
            [(t["background"], t["owner"], t["slot"]) for t in self.sequence if t["warmup"]],
            [(n, d, s) for n in (4, 16) for d in (7, 5, 4, 6) for s in ("native1", "audit", "pcp1")],
        )
        self.assertEqual([t["slot"] for t in self.sequence[-3:]], ["drain"] * 3)
        for index, trial in enumerate(self.sequence):
            self.assertEqual(trial["index"], index)
            self.assertIn(trial["background"], (4, 16))
            self.assertEqual(trial["operators"], [])
            self.assertEqual(trial["gate_impl"], "original")
            self.assertFalse(trial["pad_projections"])
            local = trial["slot"].startswith("native")
            self.assertEqual(trial["arm"], "native" if local else "split")
            self.assertEqual(trial["prefix_method"], "native" if local else "packed")
            self.assertEqual(trial["hot_method"], "native" if local else "gather")

    def test_matched_inputs_and_mirrored_timing(self):
        cases = self.report["cases"]
        self.assertEqual(len(cases), 48)
        for a, b in zip(cases[::2], cases[1::2]):
            self.assertEqual({a["background"], b["background"]}, {4, 16})
            self.assertNotEqual(a["order"], b["order"])
            for key in ("owner", "suffix", "seed", "iteration", "shard_order", "shards"):
                self.assertEqual(a[key], b[key])
        for case in cases:
            slots = ABBA if case["order"] == "ABBA" else BAAB
            self.assertEqual(tuple(case["arms"]), (*slots, "audit"))
            for slot, arm in case["arms"].items():
                trial = self.sequence[arm["index"]]
                self.assertEqual((trial["background"], trial["slot"]), (case["background"], slot))
                self.assertIs(arm["readback"]["kv_checked"], slot == "audit")
                self.assertIs(arm.get("gather_checked", False), slot == "audit")
                self.assertEqual(arm["readback"]["checked_tensors"], 56 if slot == "audit" else 0)

    def test_estimates_use_only_their_own_load(self):
        groups = self.report["by_background"]
        self.assertEqual(set(groups), {"4", "16"})
        for background in (4, 16):
            cases = [c for c in self.report["cases"] if c["background"] == background]
            for device in self.spec["devices"]:
                orders = Counter(c["order"] for c in cases if c["owner"] == device)
                self.assertEqual(orders, {"ABBA": 3, "BAAB": 3})
            block = groups[str(background)]
            self.assertEqual((block["timing_trials"], block["streams"]), (96, 96 * background))
            # The HTTP fixture merges chunks. Raw chunk delays remain observable, per-token gaps do not.
            self.assertEqual((block["aligned_trials"], block["aligned_streams"]), (0, 0))
            by_length = block["by_length"]
            for length in (2048, 4096):
                rows = [c for c in cases if c["suffix"] == length]
                timing = by_length[str(length)]["timing"]
                self.assertEqual(len(rows), 12)
                for metric in ("mixed_ms", "append_ttft_ms", "bg_append_max_chunk_gap_ms", "session_ms"):
                    self.assertEqual(timing[metric]["n"], 12)
                    self.assertEqual(timing[metric], g513_verify._timing(rows, metric))
                for metric in ("bg_append_max_gap_ms", "adjusted_tpot_ms", "mixed_gap_ms"):
                    self.assertEqual(timing[metric]["n"], 0)
        compact = json.dumps(self.report, allow_nan=False, separators=(",", ":"))
        for private in ("gathered_sha256", "prompt_ids", "output_ids"):
            self.assertNotIn(private, compact)

    def test_adjusted_tpot_for_single_token_streams(self):
        for n in (4, 16):
            worker, turns, timing = _trace()
            turns["bg"] = [dict(turns["bg"][0], index=i) for i in range(n)]
            worker.update(decode_lengths=[35] * n, decode_ids=[33] * n, top1=[34] * n + [999])
            data = (dict(timing=timing), {}, turns)
            trial = dict(slot="pcp1", warmup=False, background=n, prefix_audit=False)
            with patch.object(g518_verify, "_observe", return_value=(data, (worker, turns))):
                g520_verify._observe(self.root, self.spec, None, trial, {}, {}, {})
            self.assertEqual(data[0]["coverage"]["aligned"], n)
            self.assertAlmostEqual(timing["adjusted_tpot_ms"], 8 / 127)
            self.assertEqual(timing["mixed_gap_ms"], 9)

    def test_reject_inconsistent_load_and_projection_receipts(self):
        # Fail in the first warm-up block so these negative checks do not replay all 267 trials.
        for index, name, section, field, value in (
            (0, "armed", None, "background", 16),
            (1, "worker", "g55", "rows", 1040),
            (1, "helper-4", "g55", "rows", 1028),
            (1, "worker", "g55", "backend", "triton"),
            (1, "helper-6", "g515", "kv_calls", 112),
        ):
            path = trial_dir(self.root, self.sequence[index]) / f"{name}.json"
            original = path.read_bytes()
            row = json.loads(original)
            (row[section] if section else row)[field] = value
            try:
                save(path, row)
                with self.subTest(name=name, field=field), self.assertRaises(ValueError):
                    g5_verify.verify(self.root)
            finally:
                path.write_bytes(original)
