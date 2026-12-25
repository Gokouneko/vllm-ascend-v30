# SPDX-License-Identifier: Apache-2.0
"""Check 8192-token append evidence and the matched 4096-token control on CPU."""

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
import launch_g5
from g5_plan import save, trial_dir, trials
from test_g3_sizes import KV_MIB
from test_g5_verify import _load
from test_g59_inputs import _Characters
from test_g521 import _single_token_streams
from test_g524 import simulate as simulate_prefix
from test_launch_g1 import SHADOW


def simulate(root, spec, trial):
    # The G3 fixture counts one half of the suffix in MiB before G5 divides the full payload by width.
    with patch.dict(KV_MIB, {8192: 448}):
        simulate_prefix(root, spec, trial)


class TestG525(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        stack = ExitStack()
        cls.addClassCleanup(stack.close)
        cls.root = Path(stack.enter_context(tempfile.TemporaryDirectory()))
        args = ["--dry-run", "--exp-dir", str(SHADOW), "--model", "/local/qwen", "--out", str(cls.root)]
        with patch.object(sys, "path", sys.path[:]):
            save(cls.root / "plan.json", vars(launch_g5.parse(["--g525", *args])))
            cls.previous = vars(launch_g5.parse(["--g524", *args]))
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

    def test_paired_lengths_and_repeats(self):
        r = self.report
        self.assertEqual(r["status"], "G525_PASS")
        self.assertEqual((r["trials"], r["pcp_trials"], r["groups_closed"]), (213, 161, 1))
        self.assertEqual(
            (r["warmup_trials"], r["timing_trials"], r["audit_trials"], r["drain_trials"]), (20, 144, 48, 1)
        )
        self.assertEqual(set(r["by_length"]), {"4096", "8192"})
        for block in r["by_length"].values():
            self.assertEqual(set(block["timing"]), {"native_vs_early", "native_vs_late", "early_vs_late"})
            for timing in block["timing"].values():
                for key in (
                    "bg_tpot_mean_ms",
                    "bg_peak_contribution_ms",
                    "bg_other_contribution_ms",
                    "full_adjusted_tpot_ms",
                    "bg_append_max_gap_ms",
                    "prefix_budget_ms",
                ):
                    self.assertEqual(timing[key]["n"], 12)
        for owner in (4, 7):
            cases = [c for c in r["cases"] if c["owner"] == owner]
            orders = []
            for iteration in range(1, 7):
                pair = [c for c in cases if c["iteration"] == iteration]
                self.assertEqual(len({(c["seed"], c["order"]) for c in pair}), 1)
                orders.append(tuple(c["suffix"] for c in pair))
            self.assertEqual(Counter(orders), {(4096, 8192): 3, (8192, 4096): 3})
            for turn in ("append", "reuse"):
                for slot in ("early1", "late1"):
                    ranks = {c["shards"][slot][turn] for c in cases if c["suffix"] == 8192}
                    self.assertEqual(ranks, set(range(4)))

    def test_preserve_g524_control_and_extend_matching_prompts(self):
        previous = dict(self.previous)
        previous.pop("g525", None)  # The archived G5.24 plan predates this option.
        self.assertEqual(previous["lengths"], [2048, 3072, 4096])

        def controls(sequence):
            return [
                (t["owner"], t["seed"], t["slot"]) for t in sequence if t["suffix"] == 4096 and t["slot"] != "drain"
            ]

        self.assertEqual(controls(self.sequence), controls(trials(previous)))
        with self.assertRaises(ValueError):
            trials(dict(previous, lengths=[4096, 8192]))
        background = {}
        for case in self.report["cases"]:
            trial = self.sequence[case["arms"]["late1"]["index"]]
            path = trial_dir(self.root, trial) / "requests.jsonl"
            rows = [json.loads(line) for line in path.read_text().splitlines()]
            streams = {r["index"]: r["prompt_sha256"] for r in rows if r["turn"] == "bg"}
            self.assertEqual(len(streams), 16)
            self.assertEqual(streams, background.setdefault((case["owner"], case["seed"]), streams))
            if case["suffix"] != 8192:
                continue
            seed = case["seed"]
            old = g59_inputs.for_run(previous, seed, 4096)
            self.assertEqual(old, g59_inputs.for_run(self.spec, seed, 4096))
            new = g59_inputs.for_run(self.spec, seed, 8192)
            for key in ("prime", "answers", "shards"):
                self.assertEqual(old[key], new[key])
            target = {r["turn"]: r for r in rows if r["turn"] != "bg"}
            self.assertEqual([target[t]["prompt_tokens"] for t in ("prime", "append", "reuse")], [8161, 16384, 16512])
            # The final generated token from prime is position zero of the scheduled suffix.
            span = target["append"]["prompt_ids"][8192:]
            self.assertEqual(span, target["prime"]["output_ids"][-1:] + new["append"])
            text = "".join(map(chr, span))
            for turn, answer in old["answers"].items():
                question = "".join(map(chr, old[turn])).splitlines()[-1]
                offset = text.index(f"\n{question} {answer}.\n")
                self.assertEqual(offset, case["record_offsets"][turn])
                self.assertEqual(divmod(offset, 2048), (new["shards"][turn], 1024))

    def test_long_mixed_step_rows_and_reuse(self):
        for case in self.report["cases"]:
            if case["suffix"] != 8192:
                continue
            for slot, arm in case["arms"].items():
                local = slot.startswith("native")
                self.assertEqual((arm["width"], arm["shard"]), (1, 8192) if local else (4, 2048))
                self.assertEqual(arm["readback"]["reuse_hit"], 16384)
                for device, row in arm["linear"]["by_device"].items():
                    self.assertEqual(row["rows"], arm["shard"] + (16 if int(device) == case["owner"] else 0))
                if not local:
                    self.assertEqual(arm["transport"]["data_bytes"], 896 * 2**20)
                    self.assertEqual(arm["prefix_phase"], "append" if "late" in slot else "prime")

    def test_reject_chunked_or_stale_4096_receipts(self):
        trial = next(t for t in self.sequence if t["suffix"] == 8192 and t["slot"] == "late1")
        path = trial_dir(self.root, trial) / "worker.json"
        original = path.read_bytes()
        try:
            for change in (dict(scheduled=4096 + 16), dict(reuse_hit=12288), dict(shard=1024)):
                save(path, dict(json.loads(original), **change))
                with self.subTest(change=change), self.assertRaises(ValueError):
                    g5_verify.verify_trial(self.root, self.spec, trial)
        finally:
            path.write_bytes(original)
