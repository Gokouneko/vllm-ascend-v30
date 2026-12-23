# SPDX-License-Identifier: Apache-2.0
"""Exercise the live G5.8 launcher without starting any NPU service."""

import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import call, patch

import g55_check
import launch_g1
import launch_g5
from g5_plan import topology, trials
from test_launch_g1 import SHADOW


class TestG58Launch(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.addCleanup(setattr, sys, "path", sys.path[:])
        self.out = Path(tmp.name).resolve() / "new output"
        self.args = ["--g58", "--model", "/fake", "--out", str(self.out), "--exp-dir", str(SHADOW), "--dry-run"]

    def test_live_preview(self):
        env = dict(os.environ, MODEL="/fake", EXP=str(SHADOW), OUT=str(self.out), P_DEVICE="8")
        raw = subprocess.check_output(["bash", str(launch_g1.HERE / "run_g58.sh"), "--dry-run"], env=env, text=True)
        self.assertIn("G58 seed=19886 trials=36 rules=2048:2,4096:4", raw)
        self.assertEqual(raw.count("--worker-cls g5_worker.G5Worker"), 4)
        self.assertEqual(raw.count("-B1 order="), 16)
        self.assertEqual(raw.count("-C order="), 20)
        self.assertIn("d7-u4096-C order=(7, 4, 5, 6) shard=1024 source=D7 seed=19893 arm=n6144", raw)
        self.assertIn("d5-u2048-C order=(5, 4) shard=1024 source=D5 seed=19891 arm=triton", raw)
        self.assertFalse(self.out.exists())
        a = launch_g5.parse([*self.args, "--devices", "0,1,2,3,4,5,6,7"])
        self.assertEqual(len(launch_g5.services(a)), 17)
        self.assertEqual(a.linear_backend, "triton")

    def test_reject_conflicting_inputs(self):
        for flags in (
            ["--g57"],
            ["--linear-backend", "ascendc"],
            ["--tile-k", "128"],
            ["--no-split-k"],
            ["--pad-projections"],
            ["--devices", "0,1"],
        ):
            with self.subTest(flags=flags), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                launch_g5.parse([*self.args, *flags])

    def test_preflight_checks_both_gate_paths(self):
        config = dict(intermediate_size=6144)
        with (
            patch.object(g55_check, "exercise") as exercise,
            patch.object(g55_check, "load_backend") as load,
            patch("g57_linear.linear_for") as linear,
            redirect_stdout(io.StringIO()),
        ):
            g55_check.check_g58(config)
            with self.assertRaises(ValueError):
                g55_check.check_g58(dict(intermediate_size=4096))
        load.assert_called_once_with("triton")
        linear.assert_called_once_with("n6144")
        expected = [call(load.return_value, config, "npu:0", only=key) for key in ("qkv", "out", "gate")]
        expected.append(call(linear.return_value, config, "npu:0", only="gate"))
        self.assertEqual(exercise.call_args_list, expected)

    def test_failed_kernel_check_blocks_startup(self):
        a = launch_g5.parse(self.args)
        a.dry_run = False
        with (
            patch.object(launch_g5, "parse", return_value=a),
            patch.object(launch_g5.signal, "signal"),
            patch.object(launch_g1, "create_output", side_effect=lambda _: self.out.mkdir()),
            patch.object(launch_g1, "preflight"),
            patch.object(subprocess, "run") as check,
            patch.object(subprocess, "Popen") as start,
            redirect_stdout(io.StringIO()),
            self.assertRaisesRegex(RuntimeError, "G58 triton check failed"),
        ):
            check.return_value.returncode = 1
            launch_g5.main()
        self.assertIn("--g58", check.call_args.args[0])
        start.assert_not_called()
        report = json.loads((self.out / "summary.json").read_text())
        self.assertEqual((report["status"], report["stage"]), ("G58_FAIL", "linear_preflight"))

    def test_matrix_reuses_the_same_source_seed_for_each_arm(self):
        a = launch_g5.parse([*self.args, "--devices", "0,1,2,3"])
        self.out.mkdir()
        sequence = trials(vars(a))
        observed = []

        async def join(args, trial, device, folder):
            (folder / f"join-{device}.json").touch()

        async def bench(client, mode, folder, *, cache_salt, suffix):
            observed.append((client.seed, suffix, mode))
            return []

        with (
            patch.object(launch_g5, "wake", join),
            patch.object(launch_g5.g2_client, "benchmark", bench),
            patch("report.read_shadow", return_value=[]),
            patch("g5_verify.verify_trial", return_value=({}, {})),
            patch("g58_verify.verify", return_value={"status": "G58_CANDIDATE"}) as verify,
            redirect_stdout(io.StringIO()),
        ):
            result = launch_g5.run_matrix(a, sequence, topology(vars(a)))
        self.assertEqual(result["status"], "G58_CANDIDATE")
        self.assertEqual(observed, [(19886 + t["source"], t["suffix"], t["mode"]) for t in sequence])
        verify.assert_called_once_with(self.out)
