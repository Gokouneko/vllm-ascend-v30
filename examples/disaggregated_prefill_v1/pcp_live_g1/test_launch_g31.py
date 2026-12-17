# SPDX-License-Identifier: Apache-2.0
"""Exercise the G3.1 layout comparison on a single mocked resident service and the actual CLI dry run."""

from __future__ import annotations

import asyncio
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import launch_g1
import launch_g3
import launch_g31
from g22_plan import cache_salt, trial_dir
from g31_plan import trials
from test_launch_g1 import SHADOW


def read(path):
    return json.loads(path.read_text())


class TestLaunchG31(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(prefix="g31 test ")
        self.addCleanup(tmp.cleanup)
        self.model = Path(tmp.name).resolve()
        (self.model / "config.json").write_text("{}")
        self.out = self.model / "out"
        self.root = self.out / "C"
        self.args = [
            "--model",
            str(self.model),
            "--exp-dir",
            str(SHADOW),
            "--helper-device",
            "10",
            "--out",
            str(self.out),
        ]

    def test_shell_default_grid_uses_one_deployment(self):
        env = dict(os.environ, MODEL=str(self.model), OUT=str(self.out), EXP=str(SHADOW))
        env.update(P_DEVICE="8", D_DEVICE="9", HELPER_DEVICE="11")
        result = subprocess.run(
            ["bash", str(launch_g1.HERE / "run_g31.sh"), "--dry-run"],
            cwd=self.model,
            env=env,
            check=True,
            capture_output=True,
            text=True,
        )
        self.assertIn("4 cells, 40 trials on one resident P/D/H deployment.", result.stdout)
        self.assertIn("4 measured pairs per cell, 128 tokens per background stream.", result.stdout)
        for length in (2048, 4096):
            for background in (1, 8):
                self.assertIn(f"suffix={length}  background={background}  Z C C Z Z C C Z Z C", result.stdout)
        self.assertEqual(result.stdout.count("--worker-cls g22_worker.G22Worker"), 1)
        self.assertEqual(result.stdout.count("--enable-decoder-append-prefill"), 1)
        self.assertEqual(result.stdout.count("helper device=11"), 1)
        self.assertFalse(self.out.exists())

    def test_single_shape_with_long_background(self):
        options = ["--lengths", "1024", "--backgrounds", "8", "--pairs", "2", "--bg-output", "512"]
        with redirect_stdout(io.StringIO()) as output:
            launch_g31.main([*self.args, "--dry-run", *options])
        self.assertIn("1 cell, 6 trials on one resident P/D/H deployment.", output.getvalue())
        self.assertIn("2 measured pairs per cell, 512 tokens per background stream.", output.getvalue())
        self.assertIn("suffix=1024  background=8  Z C C Z Z C", output.getvalue())
        self.assertFalse(self.out.exists())

    def test_bad_grid_stops_before_startup(self):
        for option, value in (
            ("--lengths", "1024,1024"),
            ("--lengths", "512"),
            ("--lengths", "6144"),
            ("--lengths", "4096,"),
            ("--backgrounds", "1,1"),
            ("--backgrounds", "0"),
            ("--backgrounds", "2"),
            ("--backgrounds", "16"),
            ("--pairs", "3"),
            ("--bg-output", "95"),
            ("--bg-output", "513"),
        ):
            with self.subTest(value=value), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                launch_g31.main([*self.args, "--dry-run", option, value])
        self.assertFalse(self.out.exists())

    def resident(self, args, mode, *, worker_cls, prepare, workload, shadow):
        self.assertEqual(mode, "C")
        self.assertEqual(worker_cls, "g22_worker.G22Worker")
        self.root.mkdir()
        prepare(args, mode, self.root)
        self.plan = read(self.root / "g22.json")
        self.assertTrue(self.plan["g3"])
        self.assertTrue(self.plan["g31"])
        self.assertEqual((self.plan["lengths"], self.plan["backgrounds"]), ([4096, 1024], [8, 1]))
        self.assertEqual((self.plan["pairs"], self.plan["model"], self.plan["port"]), (2, str(self.model), 29587))
        self.sequence = trials(self.plan)
        self.assertEqual([t["mode"] for t in self.sequence], ["C"] * 24)
        self.assertEqual([t["layout"] for t in self.sequence], list("ZCCZZC") * 4)
        self.assertTrue(all(trial_dir(self.root, t).is_dir() for t in self.sequence))
        rows = asyncio.run(workload(args, mode, self.root))
        shadow(self.root, rows)
        self.assertFalse(hasattr(args, "background"))

    async def benchmark(self, args, mode, folder, **kwargs):
        current = read(self.root / "current.json")
        index = len(self.checked)
        self.assertEqual(current, self.sequence[index])
        self.assertEqual(folder, trial_dir(self.root, current))
        self.assertEqual((mode, args.background, args.bg_output), (current["mode"], current["background"], 96))
        self.assertEqual(kwargs["suffix"], current["suffix"])
        self.assertEqual(kwargs["cache_salt"], cache_salt(self.plan["nonce"], index))
        if index >= 6:
            self.assertEqual(read(self.out / "partial.json")["checked"], index // 6 * 6)
        return [current]

    async def collect(self, root, folder, rows):
        self.assertEqual(root, self.root)
        self.assertEqual(rows, [self.sequence[len(self.checked)]])
        self.assertEqual(folder, trial_dir(root, rows[0]))
        self.collected = rows[0]

    def add(self, trial):
        self.assertEqual(self.collected, trial)
        if self.fail and trial["index"] == 8:
            (self.root / "skipped.json").write_text('{"error":"layout","prompt_ids":[1]}')
            raise ValueError(f"incomplete layout for {self.model}")
        self.checked.append(trial)

    def exercise(self, status, *, fail=False):
        self.checked, self.fail = [], fail
        # A completed cell with mismatches must not suppress any subsequent cells.
        snapshot = Mock(side_effect=lambda: dict(status="G31_REVIEW", checked=len(self.checked)))
        audit = Mock(return_value=SimpleNamespace(add=self.add, report=snapshot))
        verify = Mock(return_value=dict(status=status))
        module = SimpleNamespace(Audit=audit, verify=verify)
        args = [*self.args, "--pairs", "2", "--lengths", "4096,1024", "--backgrounds", "8,1", "--bg-output", "96"]
        with (
            patch.dict(sys.modules, {"g31_verify": module}),
            patch.object(launch_g1.shutil, "which", return_value="/bin/vllm"),
            patch.object(launch_g1, "preflight") as preflight,
            patch.object(launch_g1, "run_mode", side_effect=self.resident) as run_mode,
            patch.object(launch_g3.g2_client, "benchmark", self.benchmark),
            patch.object(launch_g3.launch_g22, "_collect", self.collect),
            redirect_stdout(io.StringIO()),
            redirect_stderr(io.StringIO()),
        ):
            if status == "G31_PASS":
                launch_g31.main(args)
            else:
                with self.assertRaises(SystemExit) as exc:
                    launch_g31.main(args)
                self.assertEqual(exc.exception.code, 1)
        preflight.assert_called_once()
        run_mode.assert_called_once()
        audit.assert_called_once_with(self.out)
        self.assertEqual(snapshot.call_count, 1 if fail else 4)
        if fail:
            verify.assert_not_called()
        else:
            verify.assert_called_once_with(self.out)
            self.assertEqual(self.checked, self.sequence)
        self.assertEqual((self.out / "SUCCESS").exists(), status == "G31_PASS")
        report = read(self.out / "report.json")
        self.assertEqual(report["status"], status)
        return report

    def test_cell_checkpoints_and_final_audit(self):
        self.exercise("G31_PASS")
        self.assertEqual(read(self.out / "partial.json")["checked"], 24)

    def test_review_finishes_without_success_marker(self):
        self.exercise("G31_REVIEW")

    def test_trial_failure_retains_previous_cell(self):
        report = self.exercise("G31_FAIL", fail=True)
        self.assertEqual(report["checked"], 6)
        self.assertEqual(report["diagnostics"]["current"]["index"], 8)
        self.assertEqual(report["diagnostics"]["planned"], self.sequence[8])
        self.assertEqual(report["diagnostics"]["skipped"], {"error": "layout"})
        self.assertNotIn(str(self.model), report["error"])
