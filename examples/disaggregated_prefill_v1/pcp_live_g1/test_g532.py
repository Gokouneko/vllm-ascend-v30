# SPDX-License-Identifier: Apache-2.0
"""Check independent G5.32 inputs, balanced orders and a full CPU replay of the confirmation run."""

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
from g5_plan import resolve, save, topology, trial_dir, trials
from g513_plan import ABBA, BAAB
from test_g3_sizes import KV_MIB
from test_g5_verify import _load
from test_g59_inputs import _Characters
from test_g520 import simulate
from test_g521 import _single_token_streams
from test_g531 import FLAGS as G531_FLAGS
from test_g531 import OWNERS, _parse

FLAGS = (*G531_FLAGS, "--g532-confirm")
LENGTHS = (2560, 3072, 3584, 4096)
LOADS = (4, 16)


class TestG532Plan(unittest.TestCase):
    def test_confirm_only_with_fixed_matrix_and_seed(self):
        with patch.object(sys, "path", sys.path[:]):
            config = _parse("/unused", *FLAGS)
            self.assertEqual(config.seed, 29886)
            self.assertEqual(tuple(config.lengths), LENGTHS)
            self.assertEqual(config.rules, "2560:4,3072:4,3584:4,4096:4")
            self.assertEqual((config.budget, config.background, config.linear_backend), (8192, None, "original"))
            for args in (
                ("--g532-confirm",),
                ("--g520", "--g532-confirm"),
                (*FLAGS, "--seed", "19886"),
                (*FLAGS, "--seed", "29887"),
                (*FLAGS, "--background", "8"),
                (*FLAGS, "--rules", "2560:2,3072:4,3584:4,4096:4"),
                (*FLAGS, "--lengths", "3072,4096"),
                (*FLAGS, "--pad-projections"),
                (*FLAGS, "--chunks", "2"),
            ):
                with self.subTest(args=args), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                    _parse("/unused", *args)
            previous = _parse("/unused", *G531_FLAGS)
            self.assertEqual(previous.seed, 19886)
            old = trials(vars(previous))
            self.assertEqual(len(old), 595)
            self.assertTrue({t["seed"] for t in old}.isdisjoint(t["seed"] for t in trials(vars(config))))

    def test_seed_load_and_length_order_balance(self):
        with patch.object(sys, "path", sys.path[:]):
            sequence = trials(vars(_parse("/unused", *FLAGS)))
        blocks = [t for t in sequence if not t["warmup"] and t["slot"] == "native1"]
        self.assertEqual(len(blocks), 96)
        self.assertEqual(len({t["seed"] for t in blocks}), 12)
        positions, first_load, adjacent = Counter(), Counter(), Counter()
        for owner, iteration in product(OWNERS, range(1, 7)):
            rows = [t for t in blocks if t["owner"] == owner and t["iteration"] == iteration]
            self.assertEqual(len({t["seed"] for t in rows}), 1)
            self.assertCountEqual(((t["suffix"], t["background"]) for t in rows), product(LENGTHS, LOADS))
            # Count each length once per input, independently of the mirrored timing order.
            order = list(dict.fromkeys(t["suffix"] for t in rows))
            adjacent.update(zip(order, order[1:]))
            for pos, length in enumerate(order):
                positions[length, pos] += 1
                first = next(t["background"] for t in rows if t["suffix"] == length)
                first_load[owner, length, first] += 1
        self.assertEqual(positions, dict.fromkeys(product(LENGTHS, range(4)), 3))
        self.assertEqual(first_load, dict.fromkeys(product(OWNERS, LENGTHS, LOADS), 3))
        self.assertEqual(adjacent, dict.fromkeys(permutations(LENGTHS, 2), 3))


class TestG532Archive(unittest.TestCase):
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
        stack.enter_context(patch.dict(KV_MIB, {2560: 140, 3584: 196}))
        stack.enter_context(patch.object(g59_inputs, "_tokenizer", return_value=tokenizer))
        stack.enter_context(patch.object(g59_inputs, "score", return_value=True))
        for trial in cls.sequence:
            simulate(cls.root, cls.spec, trial)
            if not trial["warmup"] and not trial["prefix_audit"]:
                _single_token_streams(trial_dir(cls.root, trial))
        cls.report = g5_verify.verify(cls.root)

    def test_original_projections_fixed_group_and_warmups(self):
        report = self.report
        self.assertEqual(report["status"], "G532_PASS")
        self.assertEqual((report["trials"], report["pcp_trials"], report["groups_closed"]), (529, 321, 1))
        self.assertEqual((report["warmup_trials"], report["timing_trials"], report["audit_trials"]), (48, 384, 96))
        self.assertEqual(report["drain_trials"], 1)
        self.assertEqual(self.sequence[-1]["slot"], "drain")
        self.assertCountEqual(
            [(t["owner"], t["suffix"], t["background"], t["slot"]) for t in self.sequence if t["warmup"]],
            product(OWNERS, LENGTHS, LOADS, ("native1", "audit", "pcp1")),
        )
        pool = topology(self.spec)
        for i, t in enumerate(self.sequence):
            self.assertEqual((t["index"], t["warmup"]), (i, i < 48))
            self.assertIn(t["background"], LOADS)
            route = resolve(pool, t, t["suffix"])
            local = t["slot"].startswith("native")
            self.assertEqual(route.order[0], t["owner"])
            self.assertEqual(route.members, (t["owner"],) if local else (4, 5, 6, 7))
            self.assertEqual(route.shard, t["suffix"] if local else t["suffix"] // 4)
            self.assertEqual(t["prefix_method"], "native" if local else "packed")
            self.assertEqual(t["hot_method"], "native" if local else "gather")
            self.assertEqual((t["operators"], t["pad_projections"]), ([], False))

    def test_matched_trials_by_length_and_background(self):
        cases = self.report["cases"]
        self.assertEqual(len(cases), 96)
        groups = self.report["by_background"]
        self.assertEqual(set(groups), {"4", "16"})
        for load, length in product(LOADS, LENGTHS):
            block = groups[str(load)]["by_length"][str(length)]
            rows = [c for c in cases if c["background"] == load and c["suffix"] == length]
            self.assertEqual(len(rows), 12)
            for owner in OWNERS:
                orders = Counter(c["order"] for c in rows if c["owner"] == owner)
                self.assertEqual(orders, {"ABBA": 3, "BAAB": 3})
            for turn in ("append", "reuse"):
                self.assertEqual({c["shards"][turn] for c in rows}, set(range(4)))
            for name in ("append_ttft_ms", "bg_tpot_mean_ms", "full_adjusted_tpot_ms", "warm_plus_ttft_ms"):
                self.assertEqual(block["timing"][name]["n"], 12)
                self.assertEqual(block["timing"][name], g513_verify._timing(rows, name))
        for c in cases:
            slots = ABBA if c["order"] == "ABBA" else BAAB
            self.assertEqual(tuple(c["arms"]), (*slots, "audit"))
            for slot, arm in c["arms"].items():
                self.assertIs(arm["readback"]["kv_checked"], slot == "audit")
                self.assertIs(arm.get("gather_checked", False), slot == "audit")
                height = c["suffix"] if slot.startswith("native") else c["suffix"] // 4
                for device, row in arm["linear"]["by_device"].items():
                    self.assertEqual(row["rows"], height + (c["background"] if int(device) == c["owner"] else 0))
        summary = json.dumps(self.report, allow_nan=False)
        for field in ("prompt_ids", "output_ids", "gathered_sha256"):
            self.assertNotIn(field, summary)

    def test_input_ids_match_across_loads(self):
        cases = self.report["cases"]
        for seed, length in product(sorted({c["seed"] for c in cases}), LENGTHS):
            pair = [c for c in cases if c["seed"] == seed and c["suffix"] == length]
            self.assertCountEqual([c["background"] for c in pair], LOADS)
            task = g59_inputs.for_run(self.spec, seed, length)
            backgrounds = {}
            for c in pair:
                t = self.sequence[c["arms"]["native1"]["index"]]
                path = trial_dir(self.root, t) / "requests.jsonl"
                rows = [json.loads(line) for line in path.read_text().splitlines()]
                append = next(r["prompt_ids"] for r in rows if r["turn"] == "append")
                self.assertEqual(append[:8161], task["prime"])
                self.assertEqual(append[8193:], task["append"])
                backgrounds[c["background"]] = [r["prompt_ids"] for r in rows if r["turn"] == "bg"]
                self.assertEqual(len(backgrounds[c["background"]]), c["background"])
            self.assertEqual(backgrounds[4], backgrounds[16][:4])

    def test_wrong_shard_or_load_fails_replay(self):
        for i, name, key in ((0, "armed", "background"), (1, "worker", "shard")):
            path = trial_dir(self.root, self.sequence[i]) / f"{name}.json"
            saved = path.read_bytes()
            try:
                save(path, dict(json.loads(saved), **{key: 8}))
                with self.subTest(key=key), self.assertRaises(ValueError):
                    g5_verify.verify(self.root)
            finally:
                path.write_bytes(saved)
