# SPDX-License-Identifier: Apache-2.0
"""Exercise the resident-link plan, its client streams and all-rank lifetime validation on CPU."""

import io
import itertools
import json
import os
import subprocess
import sys
import tempfile
import unittest
from contextlib import ExitStack, redirect_stderr
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

import g5_verify
import g59_inputs
import g510_verify
import launch_g1
import launch_g5
from g5_plan import resolve, save, topology, trial_dir, trials
from g510_plan import VARIANTS
from test_g5_verify import _load
from test_g59 import _simulate
from test_g59_inputs import _Characters
from test_launch_g1 import SHADOW


def plan(root, *flags):
    args = ["--g510", "--dry-run", "--exp-dir", str(SHADOW), "--model", "/local/qwen", "--out", str(root)]
    with patch.object(sys, "path", sys.path[:]):
        return vars(launch_g5.parse([*args, *flags]))


def simulate(root, spec, trial):
    _simulate(root, spec, trial)
    route = resolve(topology(spec), trial, trial["suffix"])
    if route.width == 1:
        return
    folder = trial_dir(root, trial)
    variant, index = trial["variant"], trial["index"]
    first = {(4, 5, 6, 7): 2, (4, 5): 5, (6, 7): 11}[route.members]
    created = index if variant == "inline" else first
    close = variant != "resident"
    for rank, device in enumerate(route.order):
        path = folder / (f"helper-{device}.json" if rank else "worker.json")
        row = _load(path)
        row["g510"] = dict(
            variant=variant,
            created_trial=created,
            reused=created != index,
            closed=close,
            setup_ms=40 if index == created else 0.1,
            release_ms=111 if close else 0.2,
        )
        if not rank:
            row.update(teardown_ms=112 if close else 1)
        save(path, row)


class TestG510(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        stack = ExitStack()
        cls.addClassCleanup(stack.close)
        cls.root = Path(stack.enter_context(tempfile.TemporaryDirectory()))
        save(cls.root / "plan.json", plan(cls.root))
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

    def test_same_operator_counterbalanced_with_independent_cleanup(self):
        report = self.report
        self.assertEqual(report["status"], "G510_PASS")
        self.assertEqual((report["trials"], report["pcp_trials"], report["measured_trials"]), (87, 59, 72))
        self.assertEqual((report["warmup_trials"], report["drain_trials"], report["groups_closed"]), (12, 3, 3))
        self.assertEqual([c["owner"] for c in report["drain"]], [7, 5, 6])
        self.assertEqual(report["warmup"][2]["arms"]["resident"]["links"][0]["created_trial"], 2)
        for owner in (4, 5, 6, 7):
            rows = [c for c in report["cases"] if c["owner"] == owner]
            self.assertCountEqual([tuple(c["arms"]) for c in rows], list(itertools.permutations(VARIANTS)))
            for row in rows:
                for arm, data in row["arms"].items():
                    trial = self.sequence[data["index"]]
                    self.assertEqual(row["seed"], trial["seed"])
                    self.assertEqual(trial["arm"], "native" if arm == "native" else "n6144")
                    for link in data["links"]:
                        self.assertEqual(link["reused"], arm == "resident")
                        self.assertEqual(link["closed"], arm == "inline")
        self.assertNotIn("output_ids", json.dumps(report, allow_nan=False))

    def test_drain_warmup_and_merged_gaps_excluded(self):
        for block in self.report["by_length"].values():
            self.assertEqual(block["cases"], 12)
            paired = block["pairs"]["inline_vs_resident"]
            timing = paired["timing"]
            self.assertEqual(timing["teardown_ms"]["median_delta"], -111)
            self.assertAlmostEqual(timing["release_ms"]["median_delta"], -110.8)
            self.assertEqual(timing["mixed_ms"]["median_delta"], 0)
            self.assertEqual(timing["bg_append_max_gap_ms"]["n"], 0)
            for key in (
                "bg_tpot_mean_ms",
                "append_ttft_ms",
                "bg_append_max_chunk_gap_ms",
                "reuse_ttft_ms",
                "session_ms",
            ):
                self.assertEqual(timing[key]["n"], 12)
            self.assertEqual(paired["quality"]["reuse"]["both_correct"], 12)

    def test_forged_lifetime_rejected(self):
        for index, name, wrong in (
            (1, "helper-4", dict(closed=False)),
            (2, "worker", dict(reused=True)),
            (8, "worker", dict(created_trial=8)),
            (8, "helper-7", dict(variant="inline")),
            (8, "helper-6", dict(release_ms=-1)),
            (84, "helper-4", dict(closed=False)),
        ):
            with self.subTest(index=index, name=name):
                t = self.sequence[index]
                folder = trial_dir(self.root, t)
                route = resolve(topology(self.spec), t, t["suffix"])
                path = folder / f"{name}.json"
                original = path.read_bytes()
                try:
                    row = _load(path)
                    row["g510"].update(wrong)
                    save(path, row)
                    with self.assertRaisesRegex(ValueError, "link lifetime"):
                        g510_verify._links(folder, t, route, _load(folder / "worker.json"), {route.members: 2})
                finally:
                    path.write_bytes(original)

    def test_quality_and_same_input_denominators(self):
        rows = deepcopy(self.report["cases"])
        case = rows[0]
        pair = case["comparisons"]["inline_vs_resident"]
        pair["same_outputs"] = False
        pair["eligible"]["reuse"] = False
        pair["same_inputs"]["reuse"] = False
        case["arms"]["resident"]["correct"]["append"] = False
        report = g510_verify._report(rows)
        self.assertEqual(report["status"], "G510_REVIEW")
        self.assertIn("inline_vs_resident_append_lost", report["review_reasons"])
        self.assertIn("link_variant_trajectory_changed", report["review_reasons"])
        pair = report["by_length"]["4096"]["pairs"]["inline_vs_resident"]
        self.assertEqual(pair["timing"]["reuse_ttft_ms"]["n"], 11)
        self.assertEqual(pair["timing"]["append_ttft_ms"]["n"], 12)
        self.assertEqual(pair["quality"]["reuse"]["excluded"], 1)

    def test_preview_and_invalid_combinations(self):
        env = dict(os.environ, MODEL="/local/qwen", EXP=str(SHADOW), OUT=str(self.root / "preview"), P_DEVICE="8")
        raw = subprocess.check_output(
            ["bash", str(launch_g1.HERE / "run_g510.sh"), "--dry-run", "--devices", "0,1,2,3"], env=env, text=True
        )
        self.assertIn("G510 seed=19886 trials=87 rules=2048:2,4096:4", raw)
        self.assertEqual(raw.count("variant=resident"), 28)
        self.assertEqual(raw.count("variant=drain"), 3)
        self.assertIn("order=(3, 0, 1, 2)", raw)
        self.assertFalse(Path(env["OUT"]).exists())
        for flags in (["--g59"], ["--devices", "0,1"], ["--pad-projections"], ["--linear-backend", "ascendc"]):
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                plan(self.root, *flags)
