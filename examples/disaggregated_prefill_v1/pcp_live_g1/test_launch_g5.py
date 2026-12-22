# SPDX-License-Identifier: Apache-2.0
"""Exercise the multi-consumer service plan and the barrier preceding an owner's prime."""

import asyncio
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stderr
from functools import partial
from pathlib import Path
from unittest.mock import AsyncMock, patch

import launch_g1
import launch_g5 as launcher
from g1_verify import digest
from g5_plan import WAKE_MATCH, resolve, topology, trial_dir, trials, wake_id, wake_prompt
from test_launch_g1 import SHADOW


class TestLaunchG5(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.out = Path(tmp.name).resolve() / "new output"
        self.args = ["--model", "/fake/model", "--out", str(self.out), "--exp-dir", str(SHADOW), "--dry-run"]
        original = sys.path[:]
        self.addCleanup(setattr, sys, "path", original)

    def test_preview(self):
        env = dict(os.environ, MODEL="/fake", EXP=str(SHADOW), OUT=str(self.out), P_DEVICE="8")
        raw = subprocess.check_output(["bash", str(launch_g1.HERE / "run_g5.sh"), "--dry-run"], env=env, text=True)
        self.assertIn("PCP2 ((0, 1), (2, 3), (4, 5), (6, 7))", raw)
        self.assertIn("PCP4 ((0, 1, 2, 3), (4, 5, 6, 7))", raw)
        self.assertEqual(raw.count("--worker-cls g5_worker.G5Worker"), 8)
        self.assertEqual(raw.count("-B1 order="), 16)
        self.assertEqual(raw.count("-C order="), 16)
        self.assertIn("d7-u4096-C order=(7, 4, 5, 6) shard=1024", raw)
        self.assertFalse(self.out.exists())

    def test_g51_preview_covers_four_owners_and_variable_shards(self):
        env = dict(os.environ, MODEL="/fake", EXP=str(SHADOW), OUT=str(self.out), P_DEVICE="8")
        raw = subprocess.check_output(["bash", str(launch_g1.HERE / "run_g51.sh"), "--dry-run"], env=env, text=True)
        self.assertIn("G51 seed=19885 trials=32 rules=2048:2,3072:4,4096:4,6144:4", raw)
        self.assertEqual(raw.count("--worker-cls g5_worker.G5Worker"), 4)
        self.assertEqual(raw.count("-B1 order="), 16)
        self.assertEqual(raw.count("-C order="), 16)
        for d in range(4):
            order = tuple((d + i) % 4 for i in range(4))
            self.assertIn(f"d{d}-u2048-C order=({d}, {d ^ 1}) shard=1024", raw)
            for length in (3072, 4096, 6144):
                self.assertIn(f"d{d}-u{length}-C order={order} shard={length // 4}", raw)
        self.assertFalse(self.out.exists())

    def test_g51_rejects_partial_matrices_without_altering_g5(self):
        self.assertEqual(launcher.parse(self.args).seed, 19884)
        args = [*self.args, "--g51"]
        for flag, value in (
            ("--owners", "3,0"),
            ("--devices", "1,2,3,4,5,6,7,8"),
            ("--rules", "2048:2,4096:4"),
            ("--lengths", "2048,4096"),
        ):
            with self.subTest(flag=flag), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                launcher.parse([*args, flag, value])
        a = launcher.parse([*args, "--devices", "11,12,9,10", "--seed", "33", "--pad-projections"])
        self.assertEqual((a.owners, a.seed, a.pad_projections), ([11, 12, 9, 10], 33, True))

    def test_g51_matrix_uses_cross_owner_verification(self):
        a = launcher.parse([*self.args, "--g51"])
        self.out.mkdir()
        sequence = trials(vars(a))
        pool = topology(vars(a))
        with (
            patch.object(launcher, "execute_trial", AsyncMock(return_value=[])) as execute,
            patch("report.read_shadow", return_value=[]),
            patch("g5_verify.verify_trial", return_value=({}, {})),
            patch("g51_verify.verify", return_value={"status": "G51_REVIEW"}) as verify,
            patch("sys.stdout", new=io.StringIO()),
        ):
            self.assertEqual(launcher.run_matrix(a, sequence, pool)["status"], "G51_REVIEW")
        self.assertEqual(execute.await_count, 32)
        verify.assert_called_once_with(self.out)

    def test_ports_and_pinning(self):
        a = launcher.parse([*self.args, "--devices", "9,10,12,15", "--owners", "15"])
        plan = launcher.services(a)
        self.assertEqual(len(plan), 9)
        self.assertEqual(plan["prefiller"][1], 8)
        ports = set()
        for i, d in enumerate(a.devices):
            cmd, device, _ = plan[f"d{d}"]
            self.assertEqual(device, d)
            proxy = plan[f"proxy{d}"][0]
            self.assertEqual(proxy[proxy.index("--prefiller-ports") + 1], str(a.port + 1))
            self.assertEqual(proxy[proxy.index("--port") + 1], str(launcher.proxy_port(a, d)))
            self.assertEqual(proxy[proxy.index("--decoder-ports") + 1], cmd[cmd.index("--port") + 1])
            config = json.loads(cmd[cmd.index("--kv-transfer-config") + 1])
            self.assertEqual(config["engine_id"], str(i + 1))
            ports.update((config["kv_port"], int(cmd[cmd.index("--port") + 1]), launcher.proxy_port(a, d)))
        self.assertEqual(len(ports), 12)
        self.assertTrue(ports.issubset(launcher.ports(a, trials(vars(a)))))

    def test_configurable_lengths_and_single_card(self):
        a = launcher.parse([*self.args, "--rules", "1536:2,8192:8", "--owners", "6", "--lengths", "1536,2176,8192"])
        seq = trials(vars(a))
        self.assertEqual(a.budget, 8320)
        self.assertEqual([t["mode"] for t in seq], ["B1", "C", "B1", "B1", "C"])
        pool = topology(vars(a))
        self.assertEqual([resolve(pool, t, t["suffix"]).width for t in seq], [1, 2, 1, 1, 8])
        with self.assertRaisesRegex(ValueError, "chunked"):
            resolve(pool, seq[-1], 4096)
        for key, value in (
            ("--rules", "2048:2,4096:3"),
            ("--owners", "0,9"),
            ("--devices", "0,1"),
            ("--p-device", "3"),
            ("--lengths", "2175"),
            ("--lengths", "2048,2048"),
            ("--kv-port", "19003"),
            ("--link-port", "18999"),
            ("--link-port", "65535"),
        ):
            with self.subTest(key=key, value=value), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                launcher.parse([*self.args, key, value])

    def test_unlisted_suffix_keeps_configured_local_route(self):
        a = launcher.parse([*self.args, "--owners", "6", "--lengths", "3072"])
        (trial,) = trials(vars(a))
        pool = topology(vars(a))
        with patch.object(pool, "route", wraps=pool.route) as lookup:
            self.assertEqual(resolve(pool, trial, 3072).members, (6,))
            lookup.assert_called_once_with(6, 3072)

    def test_helpers_join_before_owner(self):
        a = launcher.parse([*self.args, "--owners", "6"])
        t = trials(vars(a))[-1]
        route = resolve(topology(vars(a)), t, t["suffix"])
        folder = trial_dir(self.out, t)
        folder.mkdir(parents=True)
        joined = set()

        async def wake(args, trial, device, path):
            self.assertEqual(trial, t)
            joined.add(device)
            (path / f"join-{device}.json").touch()

        async def bench(client, mode, path, *, cache_salt, suffix):
            self.assertEqual(joined, {4, 5, 7})
            self.assertEqual(json.loads((self.out / "current.json").read_text()), {"index": t["index"]})
            self.assertEqual(
                (client.port, client.link_port, mode, suffix), (launcher.proxy_port(a, 6), t["port"], "C", 4096)
            )
            self.assertEqual(len({wake_id(vars(a), t, d) for d in joined}), 3)
            return ["complete"]

        with patch.object(launcher, "wake", wake), patch.object(launcher.g2_client, "benchmark", bench):
            self.assertEqual(asyncio.run(launcher.execute_trial(a, t, route, folder)), ["complete"])

    def test_missing_join_never_arms_owner(self):
        a = launcher.parse([*self.args, "--owners", "6"])
        t = trials(vars(a))[-1]
        route = resolve(topology(vars(a)), t, t["suffix"])
        folder = trial_dir(self.out, t)
        folder.mkdir(parents=True)
        with (
            patch.object(launcher, "wake", AsyncMock()),
            patch.object(launcher.g2_client, "benchmark", AsyncMock()) as bench,
        ):
            with self.assertRaisesRegex(RuntimeError, "without joining"):
                asyncio.run(launcher.execute_trial(a, t, route, folder))
            bench.assert_not_called()

    def test_wake_uses_correct_proxy_and_ticket(self):
        a = launcher.parse([*self.args, "--owners", "6"])
        trial = trials(vars(a))[-1]
        self.out.mkdir()
        ticket = wake_id(vars(a), trial, 5)
        self.assertEqual(a.wake_match, WAKE_MATCH)

        import httpx

        def respond(request):
            self.assertEqual(request.url.port, launcher.proxy_port(a, 5))
            self.assertEqual(request.headers["X-Request-Id"], ticket)
            payload = json.loads(request.content)
            self.assertEqual((payload["max_tokens"], payload["cache_salt"]), (8, ticket))
            self.assertEqual(payload["prompt"], wake_prompt(ticket))
            self.assertTrue(payload["ignore_eos"])
            event = dict(
                id="cmpl-rewritten",
                choices=[dict(token_ids=list(range(8)))],
                proxy_metrics=dict(initial_route="pd", final_route="pd", admission_fallback=False),
            )
            return httpx.Response(200, text=f"data: {json.dumps(event)}\n\ndata: [DONE]\n\n")

        client = partial(httpx.AsyncClient, transport=httpx.MockTransport(respond))
        with patch.object(httpx, "AsyncClient", client):
            asyncio.run(launcher.wake(a, trial, 5, self.out))
        record = json.loads((self.out / "wake-5.json").read_text())
        self.assertEqual(record["request_id"], ticket)
        self.assertEqual(record["response_id"], "cmpl-rewritten")
        self.assertEqual(record["prompt_sha256"], digest(wake_prompt(ticket)))
        self.assertEqual(record["n_tokens"], 8)

    def test_failure_collects_diagnostics_and_stops_all_services(self):
        a = launcher.parse([*self.args, "--owners", "6"])
        a.dry_run = False
        import run

        def fail(args, seq, pool):
            launcher.save(self.out / "current.json", dict(index=3))
            path = trial_dir(self.out, seq[3])
            path.mkdir()
            (path / "join-4.json").touch()
            raise RuntimeError("private HTTP error")

        with (
            patch.object(launcher, "parse", return_value=a),
            patch.object(launcher.signal, "signal"),
            patch.object(launcher.socket, "socket"),
            patch.object(launch_g1, "create_output", side_effect=lambda _: self.out.mkdir()),
            patch.object(launch_g1, "preflight"),
            patch.object(launcher.subprocess, "Popen") as popen,
            patch.object(run, "wait_ready"),
            patch.object(run, "shutdown") as stop,
            patch.object(launcher, "run_matrix", fail),
            patch("sys.stdout", new=io.StringIO()),
            self.assertRaisesRegex(RuntimeError, "private HTTP"),
        ):
            popen.return_value.pid = 123
            launcher.main()
        self.assertEqual(len(stop.call_args.args[0]), 17)
        report = (self.out / "summary.json").read_text()
        self.assertNotIn("private", report)
        self.assertIn("private", (self.out / "failure.json").read_text())
        self.assertEqual(json.loads(report)["joined"], ["join-4"])
        self.assertEqual(json.loads(report)["current"]["owner"], 6)
