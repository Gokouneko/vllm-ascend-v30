# SPDX-License-Identifier: Apache-2.0
"""Replay the same-owner length sweep through the real client and simulated Qwen3 workers."""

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
import g523_verify
import launch_g5
from g5_plan import resolve, save, topology, trial_dir, trials
from g521_plan import AUDITS, ORDERS
from test_g5_verify import _load
from test_g59_inputs import _Characters
from test_g521 import _single_token_streams, simulate
from test_launch_g1 import SHADOW

LENGTHS = (2048, 3072, 4096)
OWNERS = (4, 7)


class TestG523(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        stack = ExitStack()
        cls.addClassCleanup(stack.close)
        cls.root = Path(stack.enter_context(tempfile.TemporaryDirectory()))
        args = ["--g523", "--dry-run", "--exp-dir", str(SHADOW), "--model", "/local/qwen", "--out", str(cls.root)]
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
        with patch.object(g523_verify, "verify", wraps=g523_verify.verify) as verify:
            cls.report = g5_verify.verify(cls.root)
            verify.assert_called_once_with(cls.root)

    def test_complete_static_sweep(self):
        r = self.report
        self.assertEqual(r["status"], "G523_PASS")
        self.assertEqual(r["prefix_timing"], "prepared_during_prime")
        self.assertEqual((r["trials"], r["pcp_trials"], r["groups_closed"]), (321, 243, 3))
        self.assertEqual((r["warmup_trials"], r["timing_trials"], r["audit_trials"]), (30, 216, 72))
        self.assertEqual((self.spec["background"], self.spec["linear_backend"]), (16, "original"))
        self.assertEqual(tuple(self.spec["lengths"]), LENGTHS)
        self.assertEqual(Counter(t["arm"] for t in self.sequence), {"native": 78, "split": 243})
        self.assertEqual({c["owner"] for c in r["cases"]}, set(OWNERS))
        pool = topology(self.spec)
        for t in self.sequence:
            route = resolve(pool, t, t["suffix"])
            self.assertEqual((route.width, route.shard), (t["g521_width"], t["suffix"] // route.width))
            start = t["owner"] // route.width * route.width
            self.assertEqual(route.members, tuple(range(start, start + route.width)))
            self.assertEqual(route.order[0], t["owner"])
        for length in LENGTHS:
            rows = [c for c in r["cases"] if c["suffix"] == length]
            self.assertEqual(set(r["by_length"][str(length)]["by_owner"]), {"4", "7"})
            for owner in OWNERS:
                selected = [c for c in rows if c["owner"] == owner]
                self.assertEqual(Counter(c["order"] for c in selected), dict.fromkeys(ORDERS.values(), 1))
                for turn in ("append", "reuse"):
                    self.assertEqual({c["shards"]["four1"][turn] for c in selected}, set(range(4)))

    def test_same_prime_answers_and_background_across_lengths(self):
        for owner in OWNERS:
            rows = [c for c in self.report["cases"] if c["owner"] == owner]
            self.assertEqual(len({c["seed"] for c in rows}), 6)
            observed = [tuple(c["suffix"] for c in rows if c["iteration"] == i) for i in range(1, 7)]
            self.assertCountEqual(observed, permutations(LENGTHS))
            for iteration in range(1, 7):
                group = [c for c in rows if c["iteration"] == iteration]
                self.assertEqual(sorted(c["suffix"] for c in group), list(LENGTHS))
                self.assertEqual(len({c["seed"] for c in group}), 1)
                reference = None
                for case in group:
                    suffix = case["suffix"]
                    task = g59_inputs.for_run(self.spec, case["seed"], suffix)
                    if suffix == 4096:
                        self.assertEqual(task, g59_inputs.build(self.spec["model"], case["seed"], suffix))
                    trial = self.sequence[case["arms"]["native1"]["index"]]
                    lines = (trial_dir(self.root, trial) / "requests.jsonl").read_text().splitlines()
                    requests = [json.loads(line) for line in lines]
                    bg = [x["prompt_ids"] for x in requests if x["turn"] == "bg"]
                    self.assertEqual(len(bg), 16)
                    prompt = next(x["prompt_ids"] for x in requests if x["turn"] == "append")
                    self.assertEqual(prompt[8193:], task["append"])
                    self.assertEqual(prompt[:8161], task["prime"])
                    questions = tuple("".join(map(chr, task[turn])).splitlines()[-1] for turn in ("append", "reuse"))
                    values = (task["prime"], task["answers"], questions, bg)
                    if reference is None:
                        reference = values
                    self.assertEqual(values, reference)
                    # Decode the actual scheduled span including the carried token from prime.
                    scheduled = "".join(map(chr, prompt[8192:]))
                    self.assertEqual(len(scheduled), suffix)
                    for turn, answer in task["answers"].items():
                        query = "".join(map(chr, task[turn])).splitlines()[-1]
                        offset = scheduled.index(f"\n{query} {answer}.\n")
                        self.assertEqual(offset, case["record_offsets"][turn])
                        self.assertEqual(offset % (suffix // 4), suffix // 8)
                        for slot, arm in case["arms"].items():
                            self.assertEqual(case["shards"][slot][turn], offset // arm["shard"])

    def test_3072_physical_rows_and_independent_audits(self):
        for case in self.report["cases"]:
            slots = tuple(case["arms"])
            self.assertEqual((ORDERS[slots[:-2]], slots[-2:]), (case["order"], AUDITS))
            self.assertEqual(len(case["comparisons"]), 13)
            if case["suffix"] != 3072:
                continue
            for slot, arm in case["arms"].items():
                self.assertEqual(arm["shard"], {1: 3072, 2: 1536, 4: 768}[arm["width"]])
                self.assertIs(arm["readback"]["kv_checked"], slot in AUDITS)
                self.assertIs(arm.get("gather_checked", False), slot in AUDITS)
                self.assertEqual(arm["linear"]["operators"], [])
                for device, row in arm["linear"]["by_device"].items():
                    self.assertEqual(row["rows"], arm["shard"] + (16 if int(device) == case["owner"] else 0))

    def test_prefix_sensitivity_is_paired_per_input(self):
        for length in LENGTHS:
            block = self.report["by_length"][str(length)]
            self.assertEqual(set(block["timing"]), {"native_vs_two", "native_vs_four", "two_vs_four"})
            rows = [c for c in self.report["cases"] if c["suffix"] == length]
            for pair, metrics in block["timing"].items():
                left, right = pair.split("_vs_")
                for fraction, key in ((0, "append_ttft_ms"), (0.5, "half_warm_plus_ttft_ms"), (1, "warm_plus_ttft_ms")):
                    deltas = []
                    for case in rows:
                        values = {}
                        for method in (left, right):
                            repeats = [case["arms"][method + i]["timing"] for i in ("1", "2")]
                            values[method] = sum(x["append_ttft_ms"] + fraction * x["warm_ms"] for x in repeats) / 2
                        deltas.append(values[right] - values[left])
                    self.assertEqual(metrics[key]["n"], 12)
                    self.assertAlmostEqual(metrics[key]["median_delta"], median(deltas))
                    self.assertEqual(metrics[key]["faster"], sum(x < 0 for x in deltas))

    def test_reject_unmatched_length_or_missing_retrieval_rank(self):
        cases = self.report["cases"]
        row = next(c for c in cases if c["owner"] == 7 and c["suffix"] == 3072)
        with patch.dict(row, seed=row["seed"] + 1), self.assertRaises(ValueError):
            g523_verify._report(cases, "G523")
        # Simulate the old retrieval layout where some physical ranks were never queried.
        with ExitStack() as edits:
            for c in cases:
                if c["owner"] == 7 and c["suffix"] == 2048:
                    edits.enter_context(patch.dict(c["shards"]["four1"], append=1))
            with self.assertRaises(ValueError):
                g523_verify._report(cases, "G523")

    def test_reject_3072_receipt_reusing_4096_shard(self):
        trial = next(t for t in self.sequence if t["suffix"] == 3072 and t["slot"] == "four1")
        path = trial_dir(self.root, trial) / "worker.json"
        original = path.read_bytes()
        try:
            row = json.loads(original)
            row["route"]["shard"] = 1024
            save(path, row)
            with self.assertRaises(ValueError):
                g5_verify.verify_trial(self.root, self.spec, trial)
        finally:
            path.write_bytes(original)
