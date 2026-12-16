# SPDX-License-Identifier: Apache-2.0
"""Exercise the resident G2.2 sequence with synthetic SSE, worker evidence and one decoder log."""

from __future__ import annotations

import asyncio
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from contextlib import asynccontextmanager, redirect_stderr, redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import launch_g1
import launch_g22
from g22_plan import cache_salt, trial_dir, trials
from test_g2_client import Streams
from test_launch_g1 import SHADOW


def read(path):
    return json.loads(path.read_text())


class TestLaunchG22(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(prefix="g22 test ")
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

    def test_dry_run_and_argument_limits(self):
        env = dict(os.environ, MODEL=str(self.model), OUT=str(self.out), EXP=str(SHADOW))
        env.update(P_DEVICE="8", D_DEVICE="9", HELPER_DEVICE="11")
        result = subprocess.run(
            ["bash", str(launch_g1.HERE / "run_g22.sh"), "--dry-run"],
            cwd=self.model,
            env=env,
            check=True,
            capture_output=True,
            text=True,
        )
        self.assertIn("8 background streams of 512 tokens", result.stdout)
        self.assertIn("Warmup C B1, then 4 measured pairs: B1 C C B1 B1 C C B1", result.stdout)
        self.assertEqual(result.stdout.count("--worker-cls g22_worker.G22Worker"), 1)
        self.assertEqual(result.stdout.count("--enable-decoder-append-prefill"), 1)
        self.assertEqual(result.stdout.count("helper device=11"), 1)
        for option, value in (("--bg-output", 63), ("--bg-output", 1025), ("--pairs", 3), ("--pairs", 10)):
            with self.subTest(value=value), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                launch_g22.main([*self.args, "--dry-run", option, str(value)])
        self.assertFalse(self.out.exists())

    def test_evidence_wait_is_bounded(self):
        launch_g1.parse([*self.args, "--dry-run"])
        folder = self.root / "00" / "C"
        folder.mkdir(parents=True)
        (folder / "worker.json").write_text("{}")
        with self.assertRaisesRegex(TimeoutError, "helper.json"):
            asyncio.run(launch_g22._collect(self.root, folder, [], timeout=0))
        (folder / "helper.json").write_text("{}")
        with self.assertRaisesRegex(TimeoutError, "scheduler"):
            asyncio.run(launch_g22._collect(self.root, folder, [], timeout=0))

    def resident(self, args, mode, *, worker_cls, prepare, workload, shadow):
        self.assertEqual(mode, "C")
        self.assertEqual(worker_cls, "g22_worker.G22Worker")
        self.root.mkdir()
        prepare(args, mode, self.root)
        plan = read(self.root / "g22.json")
        self.assertEqual(plan["model"], str(self.model))
        self.assertEqual((plan["pairs"], plan["background"], plan["port"]), (2, 2, 29587))
        self.assertTrue(all(trial_dir(self.root, t).is_dir() for t in trials(2)))
        rows = asyncio.run(workload(args, mode, self.root))
        shadow(self.root, rows)

    @asynccontextmanager
    async def client(self, **kwargs):
        """Check the actual active directory, salt, and trial ordering at each client invocation."""
        trial = read(self.root / "current.json")
        index = trial["index"]
        self.assertEqual(trial, trials(2)[len(self.started)])
        if index:
            self.assertEqual(read(self.out / "partial.json")["checked"], index)
        self.started.append(trial)
        folder = trial_dir(self.root, trial)
        if self.failure == "stream" and index == 2:
            (self.root / "skipped.json").write_text('{"error":"layout","model":"/hidden","prompt_ids":[1,2]}')
            raise RuntimeError(f"stream dropped for {self.model}")
        streams = Streams(folder)
        yield streams
        nonce = read(self.root / "g22.json")["nonce"]
        expected = cache_salt(nonce, index)
        self.assertNotIn(expected, self.salts)
        self.salts.add(expected)
        rows = [json.loads(line) for line in (folder / "requests.jsonl").read_text().splitlines()]
        self.assertEqual(len(rows), 5)
        with (self.root / "decoder.log").open("a") as log:
            for row in rows:
                self.assertEqual(row["cache_salt"], expected)
                self.assertEqual(streams.payloads[row["request_id"]]["cache_salt"], expected)
                if row["role"] == "append":
                    log.write(
                        f"append_pcp_shadow step={index} request={row['response_id']}-0 local_hit=8192 start=8192 "
                        "prompt=12288 scheduled=4096 block=128 generating_peers=2 reason=candidate "
                        "would_owner=2048 would_helper=2048\n"
                    )
        (folder / "worker.json").write_text("{}")
        if trial["mode"] == "C":
            asyncio.get_running_loop().call_soon((folder / "helper.json").write_text, "{}")

    def verify(self, out, *, completed=None):
        self.assertEqual(out, self.out)
        if completed is None:
            self.assertEqual(self.started, trials(2))
            return dict(status="G22_PASS")
        self.assertEqual(completed, len(self.started))
        folder = trial_dir(self.root, self.started[-1])
        self.assertEqual([r["step"] for r in read(folder / "shadow.json")], [completed - 1] * 2)
        status = "G22_REVIEW" if completed == 1 else "G22_PARTIAL"
        if self.failure == "verify" and completed == 2:
            status = "G22_FAIL"
        return dict(status=status, checked=completed)

    def exercise(self, failure=None):
        self.started, self.salts, self.failure = [], set(), failure
        modules = dict(httpx=SimpleNamespace(AsyncClient=self.client), g22_verify=SimpleNamespace(verify=self.verify))
        args = [*self.args, "--pairs", "2", "--background", "2", "--bg-output", "64"]
        with (
            patch.dict(sys.modules, modules),
            patch.object(launch_g1.shutil, "which", return_value="/bin/vllm"),
            patch.object(launch_g1, "preflight") as preflight,
            patch.object(launch_g1, "run_mode", side_effect=self.resident) as run_mode,
            redirect_stdout(io.StringIO()),
            redirect_stderr(io.StringIO()),
        ):
            if failure:
                with self.assertRaises(SystemExit) as error:
                    launch_g22.main(args)
                self.assertEqual(error.exception.code, 1)
            else:
                launch_g22.main(args)
        preflight.assert_called_once()
        run_mode.assert_called_once()
        self.assertEqual((self.out / "SUCCESS").exists(), failure is None)
        return read(self.out / "report.json")

    def test_one_service_for_six_trials_including_warmups(self):
        report = self.exercise()
        self.assertEqual(report["status"], "G22_PASS")
        self.assertEqual(len(self.salts), 6)
        self.assertEqual(read(self.out / "partial.json")["checked"], 6)

    def test_stream_failure_keeps_last_checkpoint_and_sanitized_evidence(self):
        report = self.exercise("stream")
        self.assertEqual(report["status"], "G22_FAIL")
        self.assertEqual(report["checked"], 2)
        self.assertNotIn(str(self.model), report["error"])
        self.assertEqual(report["diagnostics"]["current"], trials(2)[2])
        self.assertEqual(report["diagnostics"]["skipped"], {"error": "layout"})

    def test_failed_verification_stops_before_next_trial(self):
        report = self.exercise("verify")
        self.assertEqual(report["status"], "G22_FAIL")
        self.assertEqual(len(self.started), 2)
        self.assertEqual(report["checked"], 2)
