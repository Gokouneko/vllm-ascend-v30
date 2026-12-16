# SPDX-License-Identifier: Apache-2.0
"""Check G2.1 trial order, checkpointing and failure evidence on a CPU host."""

from __future__ import annotations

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
from unittest.mock import patch

import g2_client
import launch_g1
import launch_g21
from g21_runtime import arm_label
from test_launch_g1 import SHADOW

LABELS = ("B1", "C0", "C1", "C2", "B2")


class TestLaunchG21(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(prefix="g21 test ")
        self.addCleanup(tmp.cleanup)
        self.model = Path(tmp.name).resolve()
        (self.model / "config.json").write_text("{}")
        self.out = self.model / "out"

    def test_dry_run_lists_all_five_services_without_creating_output(self):
        env = dict(os.environ, MODEL=str(self.model), EXP=str(SHADOW), OUT=str(self.out))
        env.update(P_DEVICE="8", D_DEVICE="9", HELPER_DEVICE="11")
        result = subprocess.run(
            ["bash", str(launch_g1.HERE / "run_g21.sh"), "--dry-run"],
            cwd=self.model,
            env=env,
            check=True,
            capture_output=True,
            text=True,
        )
        self.assertIn("B1, C0, C1, C2, B2 with 8 background streams of 512 tokens", result.stdout)
        self.assertEqual(result.stdout.count("--worker-cls g2_worker.G2Worker"), 5)
        self.assertEqual(result.stdout.count("--enable-decoder-append-prefill"), 5)
        self.assertEqual(result.stdout.count("helper device=11"), 3)
        self.assertFalse(self.out.exists())

    def exercise(self, status, fail_at=None):
        argv = [
            "--model",
            str(self.model),
            "--exp-dir",
            str(SHADOW),
            "--out",
            str(self.out),
            "--helper-device",
            "10",
            "--background",
            "3",
            "--bg-output",
            "128",
        ]
        started, checkpoints = [], []

        def trial(a, mode, *, worker_cls, prepare, workload, shadow):
            self.assertEqual(a.out, self.out / LABELS[len(started)])
            self.assertEqual(mode, "B1" if len(started) in (0, 4) else "C")
            self.assertEqual(worker_cls, "g2_worker.G2Worker")
            self.assertIs(workload, g2_client.benchmark)
            self.assertIs(shadow, launch_g1.collect_shadow)
            self.assertEqual(a.bg_output, 128)
            if started:
                self.assertEqual(json.loads((self.out / "partial.json").read_text())["finished"], started)
            folder = a.out / mode
            folder.mkdir()
            prepare(a, mode, folder)
            started.append(arm_label(folder))
            self.assertEqual(
                json.loads((folder / "g2.json").read_text()),
                dict(mode=mode, port=29587, model=str(self.model), background=3),
            )
            if started[-1] == fail_at:
                (folder / "entry.json").write_text('{"decode_ids": [1234], "scheduled": 4099}')
                (folder / "skipped.json").write_text('{"error": "layout mismatch"}')
                raise RuntimeError("simulated failure")

        def verify(out, *, completed=None):
            checkpoints.append(completed)
            self.assertEqual(out, self.out)
            if completed is None:
                self.assertEqual(started, list(LABELS))
                errors = {"C2": "invalid trace"} if status == "G21_FAIL" else {}
                return dict(status=status, finished=started, errors=errors)
            self.assertEqual(completed, tuple(started))
            return dict(status="G21_PARTIAL", finished=list(completed))

        with (
            patch.dict(sys.modules, {"g21_verify": SimpleNamespace(LABELS=LABELS, verify=verify)}),
            patch.object(launch_g1.shutil, "which", return_value="/bin/vllm"),
            patch.object(launch_g1, "preflight") as preflight,
            patch.object(launch_g1, "run_mode", side_effect=trial),
            redirect_stdout(io.StringIO()),
            redirect_stderr(io.StringIO()),
        ):
            if status == "G21_PASS":
                launch_g21.main(argv)
            else:
                with self.assertRaises(SystemExit) as error:
                    launch_g21.main(argv)
                self.assertEqual(error.exception.code, 1)
        preflight.assert_called_once()
        self.assertEqual(preflight.call_args.args[0].out, self.out)
        n = LABELS.index(fail_at) if fail_at else len(LABELS)
        self.assertEqual(checkpoints, [LABELS[:i] for i in range(1, n + 1)] + ([] if fail_at else [None]))
        self.assertEqual((self.out / "SUCCESS").exists(), status == "G21_PASS")
        report = json.loads((self.out / "report.json").read_text())
        self.assertEqual(report["status"], status)
        self.assertEqual(report["finished"], list(LABELS[:n]))
        return report

    def test_status_and_checkpoint_sequence(self):
        for status in ("G21_PASS", "G21_REVIEW", "G21_FAIL"):
            with self.subTest(status=status):
                self.out = self.model / status
                report = self.exercise(status)
                if status == "G21_FAIL":
                    self.assertEqual(set(report["diagnostics"]), {"C2"})
                    self.assertNotIn("model", report["diagnostics"]["C2"]["g2"])

    def test_mid_run_failure_preserves_completed_trials_and_failed_worker_evidence(self):
        report = self.exercise("G21_FAIL", fail_at="C1")
        self.assertEqual(report["stage"], "C1")
        self.assertIn("simulated failure", report["error"])
        evidence = report["diagnostics"]["C1"]
        self.assertEqual(evidence["skipped"]["error"], "layout mismatch")
        self.assertEqual(evidence["entry"], {"scheduled": 4099})
        self.assertNotIn("model", evidence["g2"])
