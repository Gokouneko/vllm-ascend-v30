# SPDX-License-Identifier: Apache-2.0
"""CPU checks for decoder-only chunk limits and a single logical request per G4J trial."""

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
from unittest.mock import patch

import g4j_plan
import launch_g1
import launch_g4j
from g22_plan import cache_salt, trial_dir
from test_launch_g1 import SHADOW


class TestLaunchG4J(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.model = Path(tmp.name).resolve()
        (self.model / "config.json").write_text("{}")
        self.out = self.model / "new output"
        self.argv = [
            "--model",
            str(self.model),
            "--helper-device",
            "10",
            "--out",
            str(self.out),
            "--exp-dir",
            str(SHADOW),
        ]

    def test_preview_applies_one_chunk_limit_on_decoder_only(self):
        env = dict(
            os.environ,
            EXP=str(SHADOW),
            MODEL=str(self.model),
            OUT=str(self.out),
            P_DEVICE="8",
            D_DEVICE="9",
            HELPER_DEVICE="10",
        )
        for selection, total, limits in (("both", 2, 1), ("single", 1, 0), ("chunked", 1, 1)):
            lines = subprocess.check_output(
                ["bash", str(launch_g1.HERE / "run_g4j.sh"), "--dry-run", "--only", selection], env=env, text=True
            ).splitlines()
            decoders = [line for line in lines if line.startswith("decoder device=")]
            self.assertEqual(len(decoders), total)
            self.assertTrue(all("--worker-cls g4j_worker.G4JWorker" in line for line in decoders))
            self.assertTrue(all("--max-num-batched-tokens 8192" in line for line in decoders))
            limited = [line for line in lines if "--long-prefill-token-threshold" in line]
            self.assertEqual(len(limited), limits)
            if limits:
                self.assertEqual(limited, [decoders[-1]])
                self.assertIn("--long-prefill-token-threshold 2048", limited[0])
            self.assertFalse(self.out.exists())
        with self.assertRaises(SystemExit):
            launch_g4j.main([*self.argv, "--dry-run", "--seed", "42"])

    def _resident(self, args, mode, *, worker_cls, prepare, workload, shadow):
        self.assertEqual((mode, worker_cls), ("C", "g4j_worker.G4JWorker"))
        self.assertEqual((args.bg_output, args.experiment, args.seed), (128, "G4J", 19884))
        root = args.out / mode
        root.mkdir()
        prepare(args, mode, root)
        plan = json.loads((root / "g22.json").read_text())
        self.assertEqual(plan["backgrounds"], args.backgrounds)
        self.assertEqual(plan["chunks"], args.chunks)
        if self.abort and args.chunks == 2:
            raise RuntimeError("sample private error")
        asyncio.run(workload(args, mode, root))
        for trial in g4j_plan.trials(plan):
            folder = trial_dir(root, trial)
            records = json.loads((folder / "shadow.json").read_text())
            self.assertEqual([r["scheduled"] for r in records], [4096 // args.chunks, 128])

    async def _benchmark(self, args, mode, folder, *, cache_salt, suffix):
        root = args.out / "C"
        trial = json.loads((root / "current.json").read_text())
        self.assertEqual((mode, suffix), (trial["mode"], 4096))
        self.assertEqual((trial["background"], trial["g4c_stream"]), (args.background, args.g4c_stream))
        self.assertEqual(folder, trial_dir(root, trial))
        for j in range(args.chunks):
            self.assertTrue(g4j_plan.chunk_dir(root, trial, j).is_dir())
        self.salts.append(cache_salt)
        (folder / "worker.json").write_text("{}")
        if mode == "C":
            (folder / "helper.json").write_text("{}")
        rows = []
        with (root / "decoder.log").open("a") as log:
            for turn, start, tokens in ((2, 8192, 4096 // args.chunks), (3, 12288, 128)):
                rid = f"test-{trial['index']}-{turn}"
                rows.append(dict(request_id=rid, ok=True, round=turn, role="append", final_route="decoder_local"))
                reason = "short" if turn == 3 else "partial_or_padded" if args.chunks == 2 else "candidate"
                helper = 2048 if reason == "candidate" else 0
                log.write(
                    f"append_pcp_shadow step={turn} request={rid} local_hit={start} start={start} "
                    f"prompt={12288 if turn == 2 else 12416} scheduled={tokens} block=128 reason={reason} "
                    f"generating_peers={args.background if turn == 2 else 0} "
                    f"would_owner={tokens - helper} would_helper={helper}\n"
                )
        return rows

    def _run(self, *, abort=False):
        self.salts = []
        self.abort = abort
        stub = SimpleNamespace(verify=lambda out: dict(status="G4J_PASS"))
        with (
            patch.object(launch_g1.shutil, "which", return_value="vllm"),
            patch.object(launch_g1, "preflight"),
            patch.object(launch_g1, "run_mode", side_effect=self._resident),
            patch.object(launch_g4j.g2_client, "benchmark", self._benchmark),
            patch.dict(sys.modules, {"g4j_verify": stub}),
            redirect_stdout(io.StringIO()),
            redirect_stderr(io.StringIO()),
        ):
            launch_g4j.main(self.argv)

    def test_both_deployments_keep_one_request_per_trial(self):
        self._run()
        self.assertTrue((self.out / "SUCCESS").exists())
        expected = []
        for label in ("single", "chunked"):
            plan = json.loads((self.out / label / "C" / "g22.json").read_text())
            expected.extend(cache_salt(plan["nonce"], t["index"]) for t in g4j_plan.trials(plan))
        self.assertEqual(self.salts, expected)
        self.assertEqual(len(set(self.salts)), 54)
        with self.assertRaises(FileExistsError):
            self._run()

    def test_failed_second_run_preserves_first_and_keeps_error_text_local(self):
        with self.assertRaises(SystemExit):
            self._run(abort=True)
        progress = json.loads((self.out / "single" / "partial.json").read_text())
        self.assertEqual(progress["trials_completed"], 36)
        summary = json.loads((self.out / "summary.json").read_text())
        self.assertEqual((summary["status"], summary["completed"]), ("G4J_FAIL", ["single"]))
        self.assertNotIn("private error", json.dumps(summary))
        self.assertIn("private error", (self.out / "chunked" / "failure.json").read_text())
        self.assertFalse((self.out / "SUCCESS").exists())
