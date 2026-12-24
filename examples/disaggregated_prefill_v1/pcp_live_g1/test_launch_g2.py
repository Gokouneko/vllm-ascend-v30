# SPDX-License-Identifier: Apache-2.0
"""G2 command, warm handoff, mixed scheduler evidence, and service cleanup without an NPU."""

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
import launch_g2
from test_launch_g1 import SHADOW


class TestLaunchG2(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(prefix="g2 test ")
        self.addCleanup(tmp.cleanup)
        self.model = Path(tmp.name).resolve()
        (self.model / "config.json").write_text("{}")
        self.out = self.model / "out"
        self.args = ["--model", str(self.model), "--exp-dir", str(SHADOW), "--out", str(self.out)]

    def test_bash_dry_run_and_validation(self):
        env = dict(
            os.environ,
            MODEL=str(self.model),
            OUT=str(self.out),
            EXP=str(SHADOW),
            HELPER_DEVICE="11",
            P_DEVICE="8",
            D_DEVICE="9",
        )
        result = subprocess.run(
            ["bash", str(launch_g1.HERE / "run_g2.sh"), "--dry-run"],
            cwd=self.model,
            env=env,
            check=True,
            capture_output=True,
            text=True,
        )
        self.assertIn("8 background streams of 512 tokens", result.stdout)
        self.assertEqual(result.stdout.count("--worker-cls g2_worker.G2Worker"), 2)
        self.assertEqual(result.stdout.count("--enable-decoder-append-prefill"), 2)
        self.assertEqual(result.stdout.count("helper device=11"), 1)
        for extra in (
            [],
            ["--helper-device", "9"],
            ["--helper-device", "10", "--background", "17"],
            ["--helper-device", "10", "--bg-output", "63"],
            ["--helper-device", "10", "--bg-output", "2049"],
        ):
            with self.subTest(extra=extra), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                launch_g2.main([*self.args, *extra, "--dry-run"])
        self.assertFalse(self.out.exists())

    def exercise(self, status):
        args = [*self.args[:-1], str(self.out), "--helper-device", "10", "--background", "2", "--bg-output", "128"]
        launch_g1.parse([*self.args, "--helper-device", "10"])
        import run

        stopped = []
        launches = []

        def start(cmd, *, cwd, **kwargs):
            # Even the first child must see the correct settings before prime begins.
            settings = json.loads((cwd / "g2.json").read_text())
            self.assertEqual(settings, dict(mode=cwd.name, port=29587, model=str(self.model), background=2))
            launches.append(cwd.name)
            return SimpleNamespace(pid=123, wait=lambda timeout: 0)

        async def benchmark(a, mode, folder):
            self.assertEqual(a.bg_output, 128)
            rows = [dict(request_id=f"{mode}-append", role="append", ok=True, round=2, final_route="decoder_local")]
            (folder / "requests.jsonl").write_text(json.dumps(rows[0]) + "\n")
            (folder / "decoder.log").write_text(
                f"append_pcp_shadow step=1 request={mode}-append local_hit=8192 start=8192 prompt=12288 "
                "scheduled=4096 block=128 generating_peers=2 reason=candidate would_owner=2048 would_helper=2048\n"
            )
            if mode == "C":
                for key in ("warm", "warm_helper"):
                    (folder / f"{key}.json").write_text('{"ok":true}')
                if status == "G2_FAIL":
                    raise RuntimeError("simulated stream failure")
                (folder / "helper.json").write_text("{}")
            (folder / "worker.json").write_text("{}")
            return rows

        def verify(out):
            self.assertEqual(out, self.out)
            self.assertEqual([len(p) for p in stopped], [3, 4])
            for mode in ("B1", "C"):
                shadow = json.loads((out / mode / "shadow.json").read_text())
                self.assertEqual(shadow[0]["generating_peers"], 2)
            return dict(status=status)

        with (
            patch.dict(
                sys.modules,
                {
                    "g2_verify": SimpleNamespace(verify=verify),
                    "g2_bootstrap": SimpleNamespace(runtime_path=lambda: "/engine"),
                },
            ),
            patch.object(launch_g1.shutil, "which", return_value="/bin/vllm"),
            patch.object(launch_g1, "preflight"),
            # Keep asyncio's loopback sockets real when stdout is redirected.
            patch.object(launch_g1, "socket"),
            patch.object(launch_g1.subprocess, "Popen", side_effect=start),
            patch.object(launch_g1, "wait_helper"),
            patch.object(run, "check_ports"),
            patch.object(run, "wait_ready"),
            patch.object(run, "shutdown", side_effect=lambda procs: stopped.append(set(procs))),
            patch.object(g2_client, "benchmark", new=benchmark),
            redirect_stdout(io.StringIO()),
            redirect_stderr(io.StringIO()),
        ):
            if status == "G2_PASS":
                launch_g2.main(args)
            else:
                with self.assertRaises(SystemExit) as error:
                    launch_g2.main(args)
                self.assertEqual(error.exception.code, 1)
        self.assertEqual(launches, ["B1"] * 3 + ["C"] * 4)
        self.assertEqual([len(p) for p in stopped], [3, 4])
        self.assertEqual((self.out / "SUCCESS").exists(), status == "G2_PASS")
        report = json.loads((self.out / "report.json").read_text())
        self.assertEqual(report["status"], status)
        return report

    def test_pass_and_review(self):
        for status in ("G2_PASS", "G2_REVIEW"):
            with self.subTest(status=status):
                self.out = self.model / status
                self.exercise(status)

    def test_failed_stream_preserves_early_evidence(self):
        report = self.exercise("G2_FAIL")
        self.assertEqual(report["stage"], "C")
        traces = report["diagnostics"]["C"]
        self.assertTrue(traces["warm"]["ok"] and traces["warm_helper"]["ok"])
        self.assertEqual(traces["shadow"][0]["generating_peers"], 2)
