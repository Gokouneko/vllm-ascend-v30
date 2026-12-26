# SPDX-License-Identifier: Apache-2.0
"""Replay the single-step PCP4 trigger experiment with simulated Qwen3 workers on CPU."""

import asyncio
import io
import json
import sys
import tempfile
import unittest
from collections import Counter
from contextlib import ExitStack, redirect_stderr
from itertools import permutations, product
from pathlib import Path
from unittest.mock import patch

import g5_verify
import g59_inputs
import g513_verify
import launch_g5
from g5_plan import resolve, save, topology, trial_dir, trials
from g513_plan import ABBA, BAAB
from g520_plan import projection_settings
from test_g5_verify import _load
from test_g59_inputs import _Characters
from test_g520 import simulate
from test_g521 import _single_token_streams
from test_launch_g1 import SHADOW

LENGTHS = (2048, 3072, 4096)
LOADS = (4, 8, 16)
OWNERS = (7, 4)
FLAGS = ("--g520", "--g531-trigger")


def _parse(root, *flags):
    args = ["--dry-run", "--exp-dir", str(SHADOW), "--model", "/local/qwen", "--out", str(root)]
    return launch_g5.parse([*flags, *args])


class TestG531Launch(unittest.TestCase):
    def test_budget_and_incompatible_options(self):
        with patch.object(sys, "path", sys.path[:]):
            config = _parse("/unused", *FLAGS)
            self.assertIsNone(config.background)
            self.assertEqual(config.linear_backend, "original")
            self.assertEqual(config.rules, "2048:4,3072:4,4096:4")
            self.assertEqual(tuple(config.lengths), LENGTHS)
            services = launch_g5.services(config)
            for name in ("prefiller", "d4", "d5", "d6", "d7"):
                cmd = services[name][0]
                self.assertEqual(int(cmd[cmd.index("--max-num-batched-tokens") + 1]), 8192)
                self.assertGreaterEqual(int(cmd[cmd.index("--max-model-len") + 1]), 8192 + 4096 + 160)
                self.assertNotIn("--long-prefill-token-threshold", cmd)
            for flags in (
                ("--g531-trigger",),
                ("--g523", "--g531-trigger"),
                (*FLAGS, "--background", "8"),
                (*FLAGS, "--pad-projections"),
                (*FLAGS, "--rules", "2048:2,3072:4,4096:4"),
                (*FLAGS, "--lengths", "2048,4096"),
                (*FLAGS, "--chunks", "4"),
            ):
                with self.subTest(flags=flags), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                    _parse("/unused", *flags)
            original = trials(vars(_parse("/unused", "--g520")))
            self.assertEqual(len(original), 267)
            self.assertEqual({t["background"] for t in original}, {4, 16})
            with self.assertRaises(ValueError):
                projection_settings(dict(original[0], background=8))

    def test_owner_client_uses_each_load_for_both_paths(self):
        with tempfile.TemporaryDirectory() as temp, patch.object(sys, "path", sys.path[:]):
            config = _parse(temp, *FLAGS)
            pool, sequence = topology(vars(config)), trials(vars(config))
            with patch.object(launch_g5, "wake"), patch.object(launch_g5.g2_client, "benchmark") as bench:
                for load, slot in product(LOADS, ("native1", "pcp1")):
                    t = next(
                        t
                        for t in sequence
                        if not t["warmup"] and t["background"] == load and t["slot"] == slot and t["suffix"] == 3072
                    )
                    route = resolve(pool, t, t["suffix"])
                    folder = trial_dir(Path(temp), t)
                    folder.mkdir()
                    for d in route.order[1:]:
                        (folder / f"join-{d}.json").touch()
                    asyncio.run(launch_g5.execute_trial(config, t, route, folder))
                    client, mode, _ = bench.await_args.args
                    self.assertEqual((client.background, client.seed, mode), (load, t["seed"], t["mode"]))
                    self.assertEqual(bench.await_args.kwargs["suffix"], 3072)
                    self.assertIsNone(config.background)


class TestG531Archive(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        stack = ExitStack()
        cls.addClassCleanup(stack.close)
        cls.root = Path(stack.enter_context(tempfile.TemporaryDirectory()))
        with patch.object(sys, "path", sys.path[:]):
            save(cls.root / "plan.json", vars(_parse(cls.root, *FLAGS)))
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

    def test_one_resident_group_and_single_step_shards(self):
        r = self.report
        self.assertEqual(r["status"], "G531_PASS")
        self.assertEqual((r["trials"], r["pcp_trials"], r["groups_closed"]), (595, 361, 1))
        self.assertEqual((r["warmup_trials"], r["timing_trials"], r["audit_trials"]), (54, 432, 108))
        self.assertCountEqual(
            [(t["owner"], t["suffix"], t["background"], t["slot"]) for t in self.sequence if t["warmup"]],
            product(OWNERS, LENGTHS, LOADS, ("native1", "audit", "pcp1")),
        )
        self.assertEqual(self.sequence[-1]["slot"], "drain")
        pool = topology(self.spec)
        for i, t in enumerate(self.sequence):
            self.assertEqual((t["index"], t["warmup"]), (i, i < 54))
            route = resolve(pool, t, t["suffix"])
            local = t["slot"].startswith("native")
            self.assertEqual(route.order[0], t["owner"])
            self.assertEqual(route.members, (t["owner"],) if local else (4, 5, 6, 7))
            self.assertEqual(route.shard, t["suffix"] if local else t["suffix"] // 4)
            self.assertEqual(t["prefix_method"], "native" if local else "packed")
            self.assertEqual(t["hot_method"], "native" if local else "gather")
            self.assertEqual((t["operators"], t["pad_projections"]), ([], False))

    def test_same_inputs_across_loads_and_balanced_orders(self):
        cases = self.report["cases"]
        self.assertEqual(len(cases), 108)
        for i in range(0, len(cases), 3):
            group = cases[i : i + 3]
            self.assertCountEqual((c["background"] for c in group), LOADS)
            for key in ("owner", "seed", "suffix", "iteration"):
                self.assertEqual(len({c[key] for c in group}), 1)
            # Each higher load extends the same background set with additional streams.
            reference = None
            for case in sorted(group, key=lambda c: -c["background"]):
                t = self.sequence[case["arms"]["native1"]["index"]]
                rows = [
                    json.loads(line) for line in (trial_dir(self.root, t) / "requests.jsonl").read_text().splitlines()
                ]
                bg = [r["prompt_ids"] for r in rows if r["turn"] == "bg"]
                append = next(r["prompt_ids"] for r in rows if r["turn"] == "append")
                self.assertEqual(len(bg), case["background"])
                if reference is None:
                    reference = (append, bg)
                    task = g59_inputs.for_run({"g523": True, "model": self.spec["model"]}, t["seed"], t["suffix"])
                    self.assertEqual(append[:8161], task["prime"])
                    self.assertEqual(append[8193:], task["append"])
                self.assertEqual((append, bg), (reference[0], reference[1][: len(bg)]))
        for owner in OWNERS:
            rows = [c for c in cases if c["owner"] == owner]
            self.assertEqual(len({c["seed"] for c in rows}), 6)
            self.assertCountEqual(
                [tuple(c["suffix"] for c in rows if c["iteration"] == i)[::3] for i in range(1, 7)],
                permutations(LENGTHS),
            )
            for length in LENGTHS:
                subset = [c for c in rows if c["suffix"] == length]
                orders = [tuple(c["background"] for c in subset if c["iteration"] == i) for i in range(1, 7)]
                self.assertCountEqual(orders, permutations(LOADS))
                for load in LOADS:
                    self.assertEqual(
                        Counter(c["order"] for c in subset if c["background"] == load), {"ABBA": 3, "BAAB": 3}
                    )

    def test_pairing_and_audits(self):
        for c in self.report["cases"]:
            slots = ABBA if c["order"] == "ABBA" else BAAB
            self.assertEqual(tuple(c["arms"]), (*slots, "audit"))
            self.assertEqual(set(c["comparisons"]), {f"{a}_vs_{b}" for a, b in g513_verify.PAIRS})
            for slot, arm in c["arms"].items():
                self.assertIs(arm["readback"]["kv_checked"], slot == "audit")
                self.assertIs(arm.get("gather_checked", False), slot == "audit")
                height = c["suffix"] if slot.startswith("native") else c["suffix"] // 4
                for device, row in arm["linear"]["by_device"].items():
                    self.assertEqual(row["rows"], height + (c["background"] if int(device) == c["owner"] else 0))
        compact = json.dumps(self.report, allow_nan=False, separators=(",", ":"))
        for field in ("gathered_sha256", "prompt_ids", "output_ids"):
            self.assertNotIn(field, compact)

    def test_timing_is_paired_within_each_length_and_load(self):
        groups = self.report["by_background"]
        self.assertEqual(set(groups), {"4", "8", "16"})
        for load, length in product(LOADS, LENGTHS):
            block = groups[str(load)]["by_length"][str(length)]
            rows = [c for c in self.report["cases"] if c["background"] == load and c["suffix"] == length]
            self.assertEqual(len(rows), 12)
            self.assertEqual({k: v["cases"] for k, v in block["by_owner"].items()}, {"4": 6, "7": 6})
            for name in ("mixed_ms", "append_ttft_ms", "bg_tpot_mean_ms", "full_adjusted_tpot_ms", "warm_plus_ttft_ms"):
                timing = block["timing"][name]
                self.assertEqual(timing["n"], 12)
                self.assertEqual(timing, g513_verify._timing(rows, name))

    def test_reject_unpaired_seed_or_missing_shard(self):
        import g531_verify

        cases = self.report["cases"]
        with patch.dict(cases[0], seed=0), self.assertRaises(ValueError):
            g531_verify._report(cases, "G531")
        with ExitStack() as edits:
            for c in cases:
                if c["suffix"] == 2048 and c["background"] == 8:
                    edits.enter_context(patch.dict(c["shards"], append=0))
            with self.assertRaises(ValueError):
                g531_verify._report(cases, "G531")

    def test_reject_mismatched_load_or_shard(self):
        for index, name, key, value in ((0, "armed", "background", 8), (1, "worker", "shard", 1024)):
            path = trial_dir(self.root, self.sequence[index]) / f"{name}.json"
            original = path.read_bytes()
            try:
                save(path, dict(json.loads(original), **{key: value}))
                with self.subTest(key=key), self.assertRaises(ValueError):
                    g5_verify.verify(self.root)
            finally:
                path.write_bytes(original)
