# SPDX-License-Identifier: Apache-2.0
"""Check concurrent G5.2 groups, ownership changes, and teardown without starting any services."""

import asyncio
import io
import json
import os
import subprocess
import sys
import tempfile
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stderr
from pathlib import Path
from unittest.mock import patch

import launch_g1
import launch_g5 as launcher
from g5_plan import topology, trial_dir, trials
from g52_plan import rendezvous, seed_for, waves
from test_launch_g1 import SHADOW


class TestLaunchG52(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.out = Path(tmp.name).resolve() / "new output"
        self.args = ["--g52", "--model", "/fake/model", "--out", str(self.out), "--exp-dir", str(SHADOW), "--dry-run"]
        self.addCleanup(setattr, sys, "path", sys.path[:])

    def test_default_launch_and_owner_rotation(self):
        env = dict(os.environ, MODEL="/fake", EXP=str(SHADOW), OUT=str(self.out), P_DEVICE="8")
        raw = subprocess.check_output(["bash", str(launch_g1.HERE / "run_g52.sh"), "--dry-run"], env=env, text=True)
        self.assertIn("G52 seed=19886 trials=32 rules=2048:2,4096:4", raw)
        self.assertEqual(raw.count("--worker-cls g5_worker.G5Worker"), 8)
        self.assertFalse(self.out.exists())

        spec = vars(launcher.parse(self.args))
        plan = waves(spec)
        self.assertEqual(len(plan), 12)
        expected = [(2048, [0, 2, 4, 6]), (2048, [1, 3, 5, 7])] + [(4096, [d, d + 4]) for d in range(4)]
        for i, (suffix, owners) in enumerate(expected):
            native, split = plan[2 * i : 2 * i + 2]
            for batch, mode in ((native, "B1"), (split, "C")):
                self.assertEqual(
                    [(t["suffix"], t["owner"], t["mode"]) for t in batch], [(suffix, d, mode) for d in owners]
                )
            seeds = [seed_for(spec, t) for t in native]
            self.assertEqual(len(set(seeds)), len(owners))
            self.assertEqual(seeds, [seed_for(spec, t) for t in split])
        self.assertCountEqual([t for batch in plan for t in batch], trials(spec))

    def test_disallow_incomplete_or_padded_plans(self):
        for flags in (
            ["--g51"],
            ["--owners", "0,4"],
            ["--devices", "1,2"],
            ["--lengths", "2048"],
            ["--devices", "0,1,2,3", "--lengths", "2048,4096"],
            ["--rules", "2048:4,4096:4"],
            ["--pad-projections"],
        ):
            with self.subTest(flags=flags), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                launcher.parse([*self.args, *flags])

    def test_concurrent_matrix_keeps_one_marker_and_distinct_owner_inputs(self):
        args = launcher.parse([*self.args, "--devices", "11,12,9,10"])
        self.assertEqual(args.lengths, [2048])
        spec = vars(args)
        sequence, pool = trials(spec), topology(spec)
        self.assertEqual(len(sequence), 8)
        self.out.mkdir()
        indices = {(t["owner"], t["mode"]): t["index"] for t in sequence}
        markers = []
        for owners in ([11, 9], [12, 10]):
            for mode in ("B1", "C"):
                mapping = {}
                for d, members in zip(owners, ((11, 12), (9, 10))):
                    for device in members if mode == "C" else (d,):
                        mapping[str(device)] = indices[d, mode]
                markers.append(dict(wave=len(markers), index=indices[owners[0], mode], by_device=mapping))
        entered, finished, receipts = {}, set(), set()
        execute = launcher.execute_trial

        async def concurrent(a, trial, route, folder):
            marker = json.loads((self.out / "current.json").read_text())
            wave = marker["wave"]
            self.assertEqual(marker, markers[wave])
            self.assertTrue(all(t in finished for m in markers[:wave] for t in m["by_device"].values()))
            self.assertEqual(trial_dir(self.out, trial), folder)
            for device in route.members:
                self.assertEqual(marker["by_device"][str(device)], trial["index"])
            # The test times out if the launcher ever executes a wave serially.
            ready = entered.setdefault(wave, asyncio.Event())
            if trial["index"] == marker["index"]:
                await asyncio.wait_for(ready.wait(), timeout=2)
            else:
                ready.set()
            result = await execute(a, trial, route, folder)
            self.assertEqual(json.loads((self.out / "current.json").read_text()), marker)
            finished.add(trial["index"])
            return result

        async def wake(a, trial, device, folder):
            (folder / f"join-{device}.json").touch()

        async def benchmark(client, mode, folder, *, cache_salt, suffix):
            index = client.link_port - args.link_port
            trial = sequence[index]
            self.assertEqual((mode, suffix, folder), (trial["mode"], 2048, trial_dir(self.out, trial)))
            self.assertEqual(client.port, launcher.proxy_port(args, trial["owner"]))
            self.assertEqual(client.seed, seed_for(spec, trial))
            receipts.add(cache_salt)
            return []

        with (
            patch.object(launcher, "execute_trial", concurrent),
            patch.object(launcher, "wake", wake),
            patch.object(launcher.g2_client, "benchmark", benchmark),
            patch("report.read_shadow", return_value=[]),
            patch("g5_verify.verify_trial", return_value=({}, {})),
            patch("g52_verify.verify", return_value={"status": "G52_REVIEW"}) as verify,
            patch("sys.stdout", new=io.StringIO()),
        ):
            self.assertEqual(launcher.run_matrix(args, sequence, pool)["status"], "G52_REVIEW")
        verify.assert_called_once_with(self.out)
        self.assertEqual(finished, set(range(8)))
        self.assertEqual(len(receipts), 8)

    def test_failed_group_cancels_the_remaining_wave(self):
        args = launcher.parse(self.args)
        self.out.mkdir()
        started, cancelled = set(), set()

        async def fail(a, trial, route, folder):
            started.add(trial["owner"])
            if trial["owner"] == 0:
                await asyncio.sleep(0)
                raise RuntimeError("failed on owner 0")
            try:
                await asyncio.wait_for(asyncio.Event().wait(), timeout=2)
            except asyncio.CancelledError:
                cancelled.add(trial["owner"])
                raise

        with (
            patch.object(launcher, "execute_trial", fail),
            patch("g52_verify.verify") as verify,
            patch("sys.stdout", new=io.StringIO()),
            self.assertRaisesRegex(RuntimeError, "failed on owner 0"),
        ):
            launcher.run_matrix(args, trials(vars(args)), topology(vars(args)))
        self.assertEqual(started, {0, 2, 4, 6})
        self.assertEqual(cancelled, {2, 4, 6})
        verify.assert_not_called()

    def test_all_owners_must_arrive_before_forward(self):
        wave = waves(vars(launcher.parse(self.args)))[1]
        for trial in wave:
            trial_dir(self.out, trial).mkdir(parents=True)

        def arrive(trial):
            ready = rendezvous(self.out, 1, wave, trial, timeout=3)
            return ready, time.monotonic_ns()

        with ThreadPoolExecutor(max_workers=len(wave)) as pool:
            arrivals, starts = zip(*pool.map(arrive, wave))
        self.assertLessEqual(max(arrivals), min(starts))
        for trial, ready in zip(wave, arrivals):
            receipt = json.loads((trial_dir(self.out, trial) / "g52-ready.json").read_text())
            self.assertEqual(receipt, dict(wave=1, index=trial["index"], owner=trial["owner"], ready_ns=ready))

    def test_missing_aborted_and_unexpected_barrier_participants(self):
        plan = waves(vars(launcher.parse(self.args)))
        wave = plan[-1]
        owner, peer = wave
        for trial in wave:
            trial_dir(self.out, trial).mkdir(parents=True)
        with self.assertRaises(ValueError):
            rendezvous(self.out, len(plan) - 1, wave, plan[0][0], timeout=0)
        with self.assertRaises(TimeoutError):
            rendezvous(self.out, len(plan) - 1, wave, owner, timeout=0)
        for marker in ("skipped.json", "failed-5.json"):
            path = trial_dir(self.out, peer) / marker
            path.touch()
            with self.subTest(marker=marker), self.assertRaisesRegex(RuntimeError, "aborted"):
                rendezvous(self.out, len(plan) - 1, wave, owner, timeout=1)
            path.unlink()
