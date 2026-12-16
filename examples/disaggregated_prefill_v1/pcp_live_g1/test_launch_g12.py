# SPDX-License-Identifier: Apache-2.0
"""Exercise G1.2 CLI, service cleanup and report handoff without Ascend services."""

from __future__ import annotations

import io
import json
import os
import subprocess
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import g12_compare
import launch_g1
import launch_g12
from test_launch_g1 import SHADOW


class ProjectionLaunchTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(prefix="g12 testing ")
        self.addCleanup(tmp.cleanup)
        self.model = Path(tmp.name).resolve()
        (self.model / "config.json").write_text("{}")
        self.out = self.model / "result"
        self.args = ["--model", str(self.model), "--exp-dir", str(SHADOW), "--out", str(self.out)]

    def test_bash_dry_run(self):
        for helper, modes in (("", 1), ("10", 3)):
            env = dict(
                os.environ,
                MODEL=str(self.model),
                OUT=str(self.out),
                EXP=str(SHADOW),
                P_DEVICE="8",
                D_DEVICE="9",
                HELPER_DEVICE=helper,
            )
            with self.subTest(helper=helper):
                result = subprocess.run(
                    ["bash", str(launch_g1.HERE / "run_g12.sh"), "--dry-run"],
                    env=env,
                    cwd=self.model,
                    check=True,
                    capture_output=True,
                    text=True,
                )
                self.assertEqual(result.stdout.count("--worker-cls g12_worker.G12Worker"), modes)
                self.assertEqual(result.stdout.count("--enable-decoder-append-prefill"), modes)
                self.assertEqual("helper device=10" in result.stdout, bool(helper))
                self.assertFalse(self.out.exists())

    def test_projection_failure_retains_worker_evidence(self):
        def record(a, mode, *, worker_cls):
            folder = a.out / mode
            folder.mkdir()
            (folder / "projection.json").write_text('{"layer": 0}')
            raise RuntimeError("missing sample")

        with (
            patch.object(launch_g1.shutil, "which", return_value="vllm"),
            patch.object(launch_g1, "preflight"),
            patch.object(launch_g1, "run_mode", side_effect=record),
            redirect_stdout(io.StringIO()),
            redirect_stderr(io.StringIO()),
            self.assertRaises(SystemExit),
        ):
            launch_g12.main(self.args)
        report = json.loads((self.out / "report.json").read_text())
        self.assertEqual((report["status"], report["stage"]), ("G12_FAIL", "B1"))
        self.assertEqual(report["diagnostics"]["B1"]["projection"]["layer"], 0)
        self.assertFalse((self.out / "SUCCESS").exists())

    def test_three_service_groups_stop_before_verification(self):
        args = [*self.args, "--helper-device", "10"]
        launch_g1.parse(args, replay=True)
        import run

        stopped = []

        async def benchmark(a, mode, folder):
            (folder / "worker.json").write_text("{}")
            if mode == "C":
                (folder / "helper.json").write_text("{}")

        def baseline(out):
            self.assertEqual(out, self.out)
            self.assertEqual(len(stopped), 1)
            return dict(status="G12_DIFF", replay=dict(findings={"D": "split"}))

        def controls(out, report):
            self.assertEqual(out, self.out)
            self.assertEqual([len(group) for group in stopped], [3, 3, 4])
            self.assertIn("helper", stopped[2])
            report["g1"] = {"status": "G1_REVIEW"}

        process = SimpleNamespace(pid=100, wait=lambda timeout: 0)
        with (
            patch.object(launch_g1.shutil, "which", return_value="vllm"),
            patch.object(launch_g1, "preflight"),
            patch.object(launch_g1, "socket", MagicMock()),
            patch.object(launch_g1.subprocess, "Popen", return_value=process),
            patch.object(run, "check_ports"),
            patch.object(run, "wait_ready"),
            patch.object(launch_g1, "wait_helper"),
            patch.object(run, "shutdown", side_effect=lambda procs: stopped.append(set(procs))),
            patch.object(launch_g1, "benchmark", new=benchmark),
            patch.object(launch_g1, "check_shadow"),
            patch.object(g12_compare, "baseline", new=baseline),
            patch.object(g12_compare, "add_controls", new=controls),
            redirect_stdout(io.StringIO()),
        ):
            launch_g12.main(args)
        report = json.loads((self.out / "report.json").read_text())
        self.assertEqual((report["status"], report["g1"]["status"]), ("G12_DIFF", "G1_REVIEW"))
        self.assertTrue((self.out / "SUCCESS").is_file())
