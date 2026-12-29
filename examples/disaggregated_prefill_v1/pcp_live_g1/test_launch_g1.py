# SPDX-License-Identifier: Apache-2.0
"""CPU-only checks of the three-turn launcher using the site's real SSE parser."""

from __future__ import annotations

import asyncio
import io
import json
import os
import tempfile
import unittest
from contextlib import asynccontextmanager, redirect_stderr, redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import launch_g1

SHADOW = Path(__file__).resolve().parents[1] / "pcp_shadow"
if not SHADOW.is_dir():
    SHADOW = Path(os.environ.get("EXP") or launch_g1.SITE)


class Session:
    def __init__(self, folder, fallback=False):
        self.folder = folder
        self.fallback = fallback

    @asynccontextmanager
    async def stream(self, method, path, **kwargs):
        payload = kwargs["json"]

        async def lines():
            length = len(payload["prompt"])
            is_prime = length == 8161
            fallback = self.fallback and not is_prime
            initial = "pd" if is_prime else "decoder_local"
            event = dict(
                id=f"cmpl-test-{length}",
                choices=[dict(token_ids=list(range(32)))],
                proxy_metrics=dict(
                    initial_route=initial, final_route="pd" if fallback else initial, admission_fallback=fallback
                ),
            )
            yield "data: " + json.dumps(event)
            yield "data: [DONE]"

        self.armed = (self.folder / "armed.json").exists()
        if self.armed != (len(payload["prompt"]) != 8161):
            raise RuntimeError("Expected arm file only after prime")
        yield SimpleNamespace(status_code=200, aiter_lines=lines)


class LaunchTest(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = Path(work.name)
        self.argv = [
            "--model",
            "/m",
            "--exp-dir",
            str(SHADOW),
            "--out",
            str(self.root / "out"),
            "--helper-device",
            "10",
            "--dry-run",
        ]

    def test_dry_launch(self):
        stream = io.StringIO()
        with redirect_stdout(stream):
            launch_g1.main(self.argv)
        self.assertFalse((self.root / "out").exists())
        commands = stream.getvalue()
        self.assertEqual(commands.count("--worker-cls g1_worker.G1Worker"), 3)
        self.assertEqual(commands.count("g1_helper.py"), 1)
        self.assertEqual(commands.count("--enable-decoder-append-prefill"), 3)
        for extra in [["--helper-device", "9"], ["--link-port", "19002"], ["--timeout", "0"]]:
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                launch_g1.parse(self.argv + extra)

    def test_three_turns_and_reuse(self):
        a = launch_g1.parse(self.argv)
        prompts = []
        for mode in launch_g1.MODES:
            folder = self.root / mode
            folder.mkdir()
            with redirect_stdout(io.StringIO()):
                rows = asyncio.run(launch_g1.turns(a, mode, folder, Session(folder)))
            self.assertEqual([r["prompt_tokens"] for r in rows], [8161, 12288, 12416])
            self.assertEqual(len({r["session"] for r in rows}), 1)
            for prev, row in zip(rows, rows[1:]):
                end = prev["prompt_tokens"] + 32
                self.assertEqual(row["prompt_ids"][:end], prev["prompt_ids"] + prev["output_ids"])
            prompts.append([r["prompt_sha256"] for r in rows])
            self.assertEqual(json.loads((folder / "armed.json").read_text())["prompt_sha256"], prompts[-1][1])
            records = (
                "append_pcp_shadow step=10 request=cmpl-test-12288-0 local_hit=8192 start=8192 prompt=12288 "
                "scheduled=4096 block=128 generating_peers=0 reason=candidate would_owner=2048 would_helper=2048\n"
                "append_pcp_shadow step=42 request=cmpl-test-12416-0 local_hit=12288 start=12288 prompt=12416 "
                "scheduled=128 block=128 generating_peers=0 reason=short would_owner=128 would_helper=0\n"
            )
            log = folder / "decoder.log"
            log.write_text(records)
            launch_g1.check_shadow(folder, rows)
            log.write_text(records.replace("local_hit=12288", "local_hit=8192"))
            with self.assertRaisesRegex(RuntimeError, "reuse"):
                launch_g1.check_shadow(folder, rows)
        self.assertEqual(prompts[0], prompts[1])
        self.assertEqual(prompts[0], prompts[2])

    def test_helper_startup_failure_stops_all_process_groups(self):
        a = launch_g1.parse(self.argv)
        a.out.mkdir()
        a.dry_run = False
        import run

        fake = SimpleNamespace(pid=42)
        with (
            redirect_stdout(io.StringIO()),
            patch.object(run, "check_ports"),
            patch.object(run, "wait_ready"),
            patch.object(run, "shutdown") as shutdown,
            patch.object(launch_g1.socket, "socket"),
            patch.object(launch_g1.subprocess, "Popen", return_value=fake) as start,
            patch.object(launch_g1, "wait_helper", side_effect=TimeoutError("helper")),
            self.assertRaisesRegex(TimeoutError, "helper"),
        ):
            launch_g1.run_mode(a, "C")
        self.assertEqual(set(shutdown.call_args.args[0]), {"prefiller", "decoder", "proxy", "helper"})
        self.assertTrue(all(call.kwargs["start_new_session"] for call in start.call_args_list))
        self.assertEqual(start.call_args.kwargs["env"]["ASCEND_RT_VISIBLE_DEVICES"], "10")
        self.assertEqual(start.call_args.kwargs["cwd"], a.out / "C")

    def test_rejected_fallback(self):
        a = launch_g1.parse(self.argv)
        with redirect_stdout(io.StringIO()), self.assertRaisesRegex(RuntimeError, "C/append"):
            asyncio.run(launch_g1.turns(a, "C", self.root, Session(self.root, fallback=True)))
        rows = [json.loads(line) for line in (self.root / "requests.jsonl").read_text().splitlines()]
        self.assertEqual(len(rows), 2)
        self.assertFalse(rows[-1]["ok"])
        self.assertTrue(rows[-1]["admission_fallback"])


if __name__ == "__main__":
    unittest.main()
