# SPDX-License-Identifier: Apache-2.0
"""Exercise the 1P1D launcher, paired graph/eager archives, and offline reconstruction on CPU."""

import io
import json
import lzma
import signal
import sys
import tempfile
import unittest
from contextlib import ExitStack, redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import Mock, patch

import g535_model
import g541_verify
import launch_g541
from g2_client import input_rngs
from g5_plan import save
from g541_plan import LOADS, prompt, trials
from g541_receipt import validate_receipt
from test_g541_client import simulate_client
from test_g541_worker import fixture
from test_launch_g1 import SHADOW


def checkpoint():
    return dict(
        **g535_model.EXPECTED,
        dtype="bfloat16",
        config_sha256="a" * 64,
        tp=1,
        expert_parallel=False,
        kv_bytes_per_token=98304,
        weight_bytes=g535_model.WEIGHT_BYTES,
    )


async def simulate(spec, trial, folder):
    n = trial["load"]
    period = 1000000 * (10 + max(0, n - 8))
    start = 10**12 + trial["index"] * 10**11
    record = fixture(
        spec,
        trial,
        [f"req-{trial['index']}-{i:03d}" for i in range(n)],
        [9 + i % 3 for i in range(n)],
        [start + period * i for i in range(65)],
    )
    save(folder / "worker.json", record)
    simulate_client(spec, trial, folder, validate_receipt(record, spec, trial))


class TestG541(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        self.root = Path(stack.enter_context(tempfile.TemporaryDirectory())) / "trial"
        self.argv = ["--out", str(self.root), "--model", "/mock", "--exp-dir", str(SHADOW)]
        stack.enter_context(patch.object(sys, "path", [str(SHADOW), *sys.path]))
        import run

        self.run_module = run
        stack.enter_context(redirect_stdout(io.StringIO()))
        stack.enter_context(patch.object(g535_model, "inspect_model", return_value=checkpoint()))
        stack.enter_context(patch.object(signal, "signal"))
        stack.enter_context(patch("launch_g1.shutil.which", return_value="vllm"))
        stack.enter_context(patch("launch_g1.preflight"))
        self.start = stack.enter_context(patch("launch_g541.subprocess.Popen", return_value=Mock(pid=123)))
        self.shutdown = stack.enter_context(patch.object(run, "shutdown"))
        stack.enter_context(patch.object(run, "wait_ready"))
        stack.enter_context(patch.object(run, "check_ports"))
        stack.enter_context(patch("g541_client.benchmark", simulate))

    def test_load_selection_and_legacy_prompts(self):
        args = launch_g541.parse([*self.argv, "--dry-run"])
        jobs = trials(vars(args))
        self.assertEqual([t["load"] for t in jobs[:9]], list(reversed(LOADS)))
        self.assertEqual(len(jobs), 63)
        self.assertEqual([t["load"] for t in jobs[9:18]], [t["load"] for t in reversed(jobs[18:27])])
        for seed in (39987, 39992):
            bg = input_rngs(seed, None, "G5")["bg"]
            for i in range(16):
                self.assertEqual(prompt(seed, i), [bg.randrange(1000, 30000) for _ in range(256)])
        self.assertEqual(launch_g541.main([*self.argv, "--dry-run"]), 0)
        self.assertFalse(self.root.exists())
        self.assertEqual(self.start.call_count, 0)

    def test_bad_plans(self):
        for extra in (
            ["--p-device", "11"],
            ["--port", "37000"],
            ["--loads", "4,8,16"],
            ["--loads", "1,4,4"],
            ["--loads", "1,4,25"],
            ["--loads", "1,8,4"],
            ["--loads", "1,4"],
        ):
            with self.subTest(extra=extra), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                launch_g541.parse([*self.argv, *extra])

    def test_paired_smoke(self):
        self.assertEqual(launch_g541.main([*self.argv, "--smoke"]), 1)
        self.assertEqual(self.shutdown.call_count, 2)
        self.assertEqual(self.start.call_count, 6)
        report = json.loads((self.root / "summary.json").read_text())
        self.assertEqual(report["status"], "G541_SMOKE_REVIEW")
        self.assertEqual(report["trials"], 12)
        self.assertEqual(report["loads"], [1, 4, 24])
        self.assertEqual(report["profile"]["loads"], list(LOADS))
        for mode, block in report["deployments"].items():
            self.assertEqual(block["stats"]["knee"]["status"], "smoke")
            self.assertEqual(block["rows"][0]["replays"], 65 if mode == "graph" else 0)
            self.assertTrue((self.root / f"{mode}-curve.svg").is_file())
        self.assertEqual(report, g541_verify.review(g541_verify.verify(self.root)))
        archive = self.root / "graph" / "commands.json"
        commands = json.loads(archive.read_text())
        commands["decoder"][0].append("--enforce-eager")
        save(archive, commands)
        with self.assertRaisesRegex(ValueError, "graph policy"):
            g541_verify.verify(self.root)

    def test_formal_archive(self):
        self.assertEqual(launch_g541.main([*self.argv, "--mode", "graph", "--loads", "1,4,8,12,16"]), 1)
        path = self.root / "pcp-live-g541-run1-summary.json.xz"
        report = json.loads(lzma.decompress(path.read_bytes()))
        self.assertEqual(report["trials"], 35)
        self.assertEqual(report["modes"], ["graph"])
        self.assertEqual(report["deployments"]["graph"]["stats"]["knee"]["high"], [8, 12])
        out = self.root.parent / "offline"
        g541_verify.main([str(self.root / "summary.json"), "--out", str(out)])
        self.assertEqual(json.loads((out / "summary.json").read_text()), report)
        self.assertEqual((out / "graph-curve.csv").read_bytes(), (self.root / "graph-curve.csv").read_bytes())
        self.assertNotIn("req-0-000", (out / "summary.json").read_text())
        report["deployments"]["graph"]["rows"][5]["worker"]["positions"][10][0] += 1
        with self.assertRaisesRegex(ValueError, "consecutive"):
            g541_verify.review(report)

    def test_failure_releases_services_and_preserves_diagnostics(self):
        with patch("g541_client.benchmark", side_effect=RuntimeError("local error")), self.assertRaises(RuntimeError):
            launch_g541.main([*self.argv, "--mode", "eager", "--smoke"])
        self.assertEqual(self.shutdown.call_count, 1)
        report = json.loads((self.root / "summary.json").read_text())
        self.assertEqual((report["status"], report["stage"]), ("G541_SMOKE_FAIL", "decode"))
        self.assertEqual(report["current"]["load"], 24)
        self.assertNotIn("local error", str(report))
        self.assertIn("local error", (self.root / "failure.json").read_text())
