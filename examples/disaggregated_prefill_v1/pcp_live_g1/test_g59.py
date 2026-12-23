# SPDX-License-Identifier: Apache-2.0
"""Check G5.9 balance, prompt validation, evidence, paired scores and timing without NPUs."""

import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from collections import Counter
from contextlib import ExitStack, redirect_stderr
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

import g5_verify
import g59_inputs
import g59_verify
import launch_g1
import launch_g5
from g1_verify import LAYERS, digest
from g5_plan import resolve, save, topology, trial_dir, trials
from g59_plan import ARMS
from test_g5_verify import _capture, _load, _write_rows
from test_g59_inputs import _Characters
from test_launch_g1 import SHADOW


def _plan(root, *flags):
    args = ["--g59", "--model", "/local/qwen", "--out", str(root), "--exp-dir", str(SHADOW), "--dry-run"]
    with patch.object(sys, "path", sys.path[:]):
        return vars(launch_g5.parse([*args, *flags]))


def _simulate(root, spec, trial):
    _capture(root, dict(spec, seed=trial["seed"]), trial)
    folder = trial_dir(root, trial)
    route = resolve(topology(spec), trial, trial["suffix"])
    state = dict(pid=50 + route.owner, group_id=200 + route.owner)
    save(folder / "warm.json", dict(_load(folder / "warm.json"), **state))
    for rank, device in enumerate(route.order):
        path = folder / (f"helper-{device}.json" if rank else "worker.json")
        row = _load(path)
        if not rank:
            # Warm-up values should never contribute to timing summaries.
            row.update(**state, mixed_ms=999 if trial["warmup"] else 5 if route.width == 1 else 3)
        keys = trial["operators"]
        evidence = dict(
            operators=keys,
            backend="triton",
            gate_impl=trial["gate_impl"],
            counts={name: LAYERS if name in keys else 0 for name in ("qkv", "out", "gate", "down")},
            rows=route.shard + (0 if rank else 8),
        )
        save(path, dict(row, g55=evidence, g59_arm=trial["arm"]))


class TestG59(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        stack = ExitStack()
        cls.addClassCleanup(stack.close)
        cls.root = Path(stack.enter_context(tempfile.TemporaryDirectory()))
        save(cls.root / "plan.json", _plan(cls.root))
        cls.spec = _load(cls.root / "plan.json")
        cls.sequence = trials(cls.spec)
        tokenizer = _Characters.from_file("/local/qwen/tokenizer.json")
        tokenizer.no_padding()
        tokenizer.no_truncation()
        stack.enter_context(patch.object(g59_inputs, "_tokenizer", return_value=tokenizer))
        for t in cls.sequence:
            _simulate(cls.root, cls.spec, t)
        with patch.object(g59_inputs, "score", return_value=True):
            cls.summary = g5_verify.verify(cls.root)

    def test_plan_and_preview(self):
        self.assertEqual(len({t["seed"] for t in self.sequence}), 24)
        for length in (2048, 4096):
            chosen = [t for t in self.sequence if t["suffix"] == length and not t["warmup"]]
            self.assertEqual(Counter(t["arm"] for t in chosen), dict.fromkeys(ARMS, 10))
            edges = Counter()
            for i in range(0, len(chosen), 5):
                group = chosen[i : i + 5]
                self.assertEqual(len({(t["owner"], t["seed"]) for t in group}), 1)
                order = [t["arm"] for t in group]
                edges.update(zip(order, order[1:]))
            self.assertEqual(len(edges), 20)
            self.assertEqual(set(edges.values()), {2})
        env = dict(os.environ, MODEL="/local/qwen", EXP=str(SHADOW), OUT=str(self.root / "preview"), P_DEVICE="8")
        raw = subprocess.check_output(["bash", str(launch_g1.HERE / "run_g59.sh"), "--dry-run"], env=env, text=True)
        self.assertIn("G59 seed=19886 trials=120 rules=2048:2,4096:4", raw)
        self.assertEqual(raw.count("warmup=True"), 20)
        self.assertEqual(raw.count("-C order="), 72)
        self.assertFalse(Path(env["OUT"]).exists())
        for flags in (["--devices", "0,1"], ["--g58"], ["--pad-projections"], ["--linear-backend", "ascendc"]):
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                _plan(self.root, *flags)

    def test_full_archive_excludes_warmup_and_merged_token_gaps(self):
        report = self.summary
        self.assertEqual((report["status"], report["trials"], report["measured_trials"]), ("G59_PASS", 120, 100))
        self.assertEqual((report["pcp_trials"], report["warmup_trials"]), (72, 20))
        self.assertEqual(len(report["cases"]), 20)
        self.assertNotIn("output_ids", json.dumps(report, allow_nan=False))
        for block in report["by_length"].values():
            self.assertEqual(block["correct"]["n6144"], dict(append=10, reuse=10))
            pair = block["pairs"]["native_vs_triton"]
            self.assertEqual(pair["timing"]["mixed_ms"]["median_delta"], -2)
            self.assertEqual(pair["timing"]["mixed_ms"]["faster"], 10)
            self.assertEqual(pair["timing"]["bg_append_max_gap_ms"]["n"], 0)
            self.assertEqual(pair["timing"]["bg_append_max_chunk_gap_ms"]["n"], 10)
            self.assertEqual(pair["quality"]["reuse"]["both_correct"], 10)

    def test_regressions_are_not_cancelled_by_gains(self):
        cases = deepcopy(self.summary["cases"])
        cases[0]["arms"]["triton"]["correct"]["reuse"] = False
        cases[2]["arms"]["native"]["correct"]["reuse"] = False
        report = g59_verify._report(cases)
        self.assertEqual(report["status"], "G59_REVIEW")
        self.assertIn("reuse_lost", report["review_reasons"])
        quality = report["by_length"]["4096"]["pairs"]["native_vs_triton"]["quality"]["reuse"]
        self.assertEqual((quality["lost"], quality["gained"]), (1, 1))

    def test_exclude_changed_or_leaked_reuse_but_keep_append_timing(self):
        cases = deepcopy(self.summary["cases"])
        pair = cases[0]["comparisons"]["native_vs_triton"]
        pair["same_outputs"] = False
        self.assertEqual(g59_verify._report(cases)["status"], "G59_CANDIDATE")
        pair["eligible"]["reuse"] = False
        report = g59_verify._report(cases)
        self.assertIn("reuse_not_comparable", report["review_reasons"])
        data = report["by_length"]["4096"]["pairs"]["native_vs_triton"]
        self.assertEqual(data["quality"]["reuse"]["n"], 9)
        self.assertEqual(data["timing"]["mixed_ms"]["n"], 10)
        trial = self.sequence[20]
        record, turns = g5_verify.verify_trial(self.root, self.spec, trial)
        left = (dict(reuse_leaked=False), record, turns)
        right = (dict(reuse_leaked=True), record, turns)
        self.assertFalse(g59_verify._compare(left, right)["eligible"]["reuse"])
        other = deepcopy(turns)
        other["reuse"]["prompt_ids"][-1] += 1
        self.assertFalse(g59_verify._compare(left, (left[0], record, other))["eligible"]["reuse"])

    def test_reject_wrong_helper_or_altered_prompt_with_updated_digest(self):
        trial = next(t for t in self.sequence if t["arm"] == "n6144")
        folder = trial_dir(self.root, trial)
        path = folder / "helper-4.json"
        original = path.read_bytes()
        try:
            save(path, dict(_load(path), g59_arm="triton"))
            with self.assertRaisesRegex(ValueError, "arm or probe"):
                g59_verify._case(self.root, self.spec, topology(self.spec), self.sequence[:5], {})
        finally:
            path.write_bytes(original)
        stream = folder / "requests.jsonl"
        self.addCleanup(stream.write_bytes, stream.read_bytes())
        rows = [json.loads(line) for line in stream.read_text().splitlines()]
        reuse = next(r for r in rows if r["turn"] == "reuse")
        reuse["prompt_ids"][-1] += 1
        reuse["prompt_sha256"] = digest(reuse["prompt_ids"])
        _write_rows(folder, rows)
        with self.assertRaisesRegex(ValueError, "prompt does not match"):
            g5_verify.verify_trial(self.root, self.spec, trial)
