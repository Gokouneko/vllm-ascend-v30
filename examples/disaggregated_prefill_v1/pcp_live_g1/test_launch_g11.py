# SPDX-License-Identifier: Apache-2.0
"""CPU tests for the replay launcher and its evidence checks."""

from __future__ import annotations

import io
import json
import struct
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import launch_g1
import launch_g11
from g11_compare import STAGES
from test_g1_verify import arm, write
from test_launch_g1 import SHADOW


def make_run(a, mode, *, worker_cls):
    folder = a.out / mode
    arm(folder)
    w = json.loads((folder / "worker.json").read_text())
    w["model"] = str(a.model)
    w["layer0"] = {s: {k: "b" * 64 for k in STAGES if s == "H" or not k.startswith("tail_")} for s in ("D", "H")}
    write(folder / "worker.json", w)
    if mode == "B1" and worker_cls == "g11_worker.G11Worker":
        comparisons = {}
        for name in ("native_vs_A", "A_vs_A2", "A_vs_B", "C1_vs_C2", "A_vs_C1", "B_vs_C2", "A_vs_C2"):
            comparisons[name] = {side: {"different_values": 0} for side in ("D", "H")}
        write(
            folder / "replay.json",
            dict(
                layer=0,
                request=w["request"],
                prompt_sha256=w["prompt_sha256"],
                comparisons=comparisons,
                findings={"D": "all_equal", "H": "all_equal"},
                capture=dict(query_length=4096, kv_length=12288, block_size=128),
                reference=[{"abs_position": p} for p in (8192, 8195, 10239, 10240, 12287)],
                status="G11_MATCH",
            ),
        )


class ReplayLaunchTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        write(root / "config.json", {})
        self.out = root / "out"
        self.argv = ["--model", str(root), "--out", str(self.out), "--exp-dir", str(SHADOW), "--seed", "1"]

    def test_dry_plan(self):
        for extra, count in (([], 1), (["--helper-device", "10", "--link-port", "30010"], 3)):
            buf = io.StringIO()
            with self.subTest(extra=extra), redirect_stdout(buf):
                launch_g11.main([*self.argv, "--dry-run", *extra])
                commands = buf.getvalue()
                self.assertEqual(commands.count("--worker-cls g11_worker.G11Worker"), count)
                self.assertEqual(commands.count("--enable-decoder-append-prefill"), count)
                self.assertEqual(commands.count("g1_helper.py"), int(bool(extra)))
                self.assertEqual("--port 30010" in commands, bool(extra))
                self.assertFalse(self.out.exists())
        for extra in (["--link-port", "30010"], ["--d-device", "8"], ["--helper-device", "9"]):
            with self.subTest(extra=extra), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                launch_g11.main([*self.argv, "--dry-run", *extra])

    def launch(self, *extra, run_mode=make_run):
        with (
            patch.object(launch_g1.shutil, "which", return_value="/bin/vllm"),
            patch.object(launch_g1.subprocess, "run", return_value=SimpleNamespace(returncode=0)),
            patch.object(launch_g1, "run_mode", side_effect=run_mode),
            redirect_stdout(io.StringIO()),
            redirect_stderr(io.StringIO()),
        ):
            launch_g11.main([*self.argv, *extra])

    def test_replay_validation(self):
        self.launch()
        self.assertTrue((self.out / "SUCCESS").exists())
        self.assertEqual(json.loads((self.out / "report.json").read_text())["status"], "G11_MATCH")
        worker = self.out / "B1" / "worker.json"
        data = json.loads(worker.read_text())
        data["layer0"]["H"]["o_input"] = "c" * 64
        write(worker, data)
        self.assertEqual(launch_g11.baseline(self.out)["status"], "G11_INVALID")
        data["layer0"]["H"]["o_input"] = "b" * 64
        write(worker, data)
        file = self.out / "B1" / "replay.json"
        replay = json.loads(file.read_text())
        replay["comparisons"]["A_vs_B"]["H"]["different_values"] = 1
        write(file, replay)
        with self.assertRaisesRegex(ValueError, "inconsistent"):
            launch_g11.baseline(self.out)
        replay["status"] = "G11_DIFF"
        write(file, replay)
        self.assertEqual(launch_g11.baseline(self.out)["status"], "G11_DIFF")
        replay["comparisons"]["native_vs_A"]["D"]["different_values"] = 1
        replay["status"] = "G11_INVALID"
        write(file, replay)
        self.assertEqual(launch_g11.baseline(self.out)["status"], "G11_INVALID")
        for edit in (dict(request="foreign"), dict(layer=1), dict(comparisons={})):
            write(file, {**replay, **edit})
            with self.subTest(edit=edit), self.assertRaises((KeyError, ValueError)):
                launch_g11.baseline(self.out)
        write(file, replay)
        (file.parent / "logits.bin").write_bytes(struct.pack("<4f", 3, 2, 1, 0))
        with self.assertRaisesRegex(ValueError, "first append token"):
            launch_g11.baseline(self.out)

    def test_control_failure_keeps_replay(self):
        def fail(a, mode, **kwargs):
            make_run(a, mode, **kwargs)
            if mode == "C":
                raise RuntimeError("link closed")

        with self.assertRaises(SystemExit):
            self.launch("--helper-device", "10", run_mode=fail)
        report = json.loads((self.out / "report.json").read_text())
        self.assertEqual((report["status"], report["stage"]), ("G11_FAIL", "C"))
        self.assertEqual(report["replay"]["request"], report["B1"]["worker"]["request"])
        self.assertIn("helper", report["diagnostics"]["C"])
        self.assertFalse((self.out / "SUCCESS").exists())

    def test_control_verdict_overrides_replay(self):
        def invalidate(out, report):
            if (out / "B2" / "worker.json").exists() and (out / "C" / "helper.json").exists():
                report["status"] = "G11_INVALID"

        module = SimpleNamespace(add_controls=invalidate)
        with patch.dict(sys.modules, {"g11_compare": module}), self.assertRaises(SystemExit):
            self.launch("--helper-device", "10")
        report = json.loads((self.out / "report.json").read_text())
        self.assertEqual((report["status"], report["replay"]["status"]), ("G11_INVALID", "G11_MATCH"))
        self.assertFalse((self.out / "SUCCESS").exists())


if __name__ == "__main__":
    unittest.main()
