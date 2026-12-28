# SPDX-License-Identifier: Apache-2.0
"""Verify the mirrored three-path control, matched inputs and local owner launch on CPU."""

import asyncio
import io
import lzma
import sys
import tempfile
import unittest
from collections import Counter
from contextlib import redirect_stderr, redirect_stdout
from itertools import permutations, product
from pathlib import Path
from unittest.mock import patch

import g518_results
import launch_g5
from g5_plan import resolve, topology, trial_dir, trials
from g520_plan import projection_settings
from g534_plan import ORDERS, WARMUP
from test_g531 import FLAGS as TRIGGER_FLAGS
from test_g531 import _parse

FLAGS = (*TRIGGER_FLAGS, "--g534-control")


class TestG534Plan(unittest.TestCase):
    def setUp(self):
        self.enter_path = patch.object(sys, "path", sys.path[:])
        self.enter_path.start()
        self.addCleanup(self.enter_path.stop)

    def test_fixed_matrix_and_isolation(self):
        args = _parse("/unused", *FLAGS)
        self.assertEqual((args.rules, args.lengths, args.seed), ("4096:4", [4096], 39986))
        self.assertEqual((args.budget, args.linear_backend, args.background), (8192, "original", None))
        for flags in (
            ("--g534-control",),
            ("--g520", "--g534-control"),
            (*FLAGS, "--g532-confirm"),
            (*FLAGS, "--seed", "29886"),
            (*FLAGS, "--rules", "4096:2"),
            (*FLAGS, "--lengths", "2048,4096"),
            (*FLAGS, "--background", "8"),
            (*FLAGS, "--pad-projections"),
            (*FLAGS, "--chunks", "2"),
        ):
            with self.subTest(flags=flags), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                _parse("/unused", *flags)
        previous = trials(vars(_parse("/unused", *TRIGGER_FLAGS, "--g532-confirm")))
        self.assertTrue(all("prepare_only" not in t for t in previous))
        with self.assertRaises(ValueError):
            projection_settings(dict(previous[0], slot="warm1", prepare_only=True))

    def test_routes_and_settings(self):
        args = _parse("/unused", *FLAGS)
        pool, jobs = topology(vars(args)), trials(vars(args))
        self.assertEqual((len(jobs), jobs[-1]["slot"]), (185, "drain"))
        self.assertCountEqual(
            [(t["owner"], t["background"], t["slot"]) for t in jobs if t["warmup"]],
            product((4, 7), (4, 16), WARMUP),
        )
        ports = set(launch_g5.ports(args, jobs))
        for i, t in enumerate(jobs):
            self.assertEqual((t["index"], t["warmup"]), (i, i < 16))
            local = t["slot"].startswith(("native", "warm"))
            self.assertIs(t["prepare_only"], t["slot"].startswith("warm"))
            self.assertEqual(t["port"] in ports, t["prepare_only"] or not local)
            self.assertEqual((t["operators"], t["pad_projections"]), ([], False))
            route = resolve(pool, t, 4096)
            self.assertEqual((route.width, route.shard), (1, 4096) if local else (4, 1024))
            self.assertEqual((t["poll_ms"], t["hot_method"]), (0, "native") if local else (1, "gather"))
            if local:
                self.assertEqual(t["mode"], "B1")
                for key in ("arm", "check", "variant", "prefix_method"):
                    self.assertEqual(t[key], "native")
        warm = next(t for t in jobs if t["prepare_only"])
        for change in (dict(prepare_only=False), dict(slot="native1"), dict(background=8), dict(check="batched")):
            with self.subTest(change=change), self.assertRaises(ValueError):
                projection_settings(dict(warm, **change))

    def test_all_six_mirrored_orders_on_each_owner_and_load(self):
        self.assertEqual(set(ORDERS.values()), {"".join(p + p[::-1]) for p in permutations("NWP")})
        for devices, owners in (("4,5,6,7", (4, 7)), ("0,1,2,3", (0, 3))):
            jobs = trials(vars(_parse("/unused", *FLAGS, "--devices", devices)))[16:-1]
            orders, inputs = Counter(), Counter()
            for i in range(0, len(jobs), 7):
                block = jobs[i : i + 7]
                self.assertEqual(block[-1]["slot"], "audit")
                ((owner, load, seed),) = {(t["owner"], t["background"], t["seed"]) for t in block}
                orders[owner, load, ORDERS[tuple(t["slot"] for t in block[:-1])]] += 1
                inputs[owner, load, seed] += 1
            self.assertEqual(orders, dict.fromkeys(product(owners, (4, 16), ORDERS.values()), 1))
            self.assertEqual(inputs, dict.fromkeys(product(owners, (4, 16), range(39987, 39993)), 1))
            self.assertEqual({seed % 4 for _, _, seed in inputs}, set(range(4)))

    def test_prepare_only_waits_for_helpers_before_local_append(self):
        async def check(root):
            config = _parse(root, *FLAGS)
            config.timeout = 1
            job = next(t for t in trials(vars(config)) if not t["warmup"] and t["prepare_only"])
            route = resolve(topology(vars(config)), job, 4096)
            folder = trial_dir(root, job)
            folder.mkdir()
            joined, done = set(), asyncio.Event()

            async def wake(args, trial, device, receipts):
                self.assertEqual(receipts, folder / "prepare")
                joined.add(device)
                (receipts / f"join-{device}.json").touch()
                await done.wait()

            async def bench(client, mode, location, **kwargs):
                self.assertEqual(joined, set(config.devices) - {job["owner"]})
                self.assertEqual((mode, location, kwargs["suffix"]), ("B1", folder, 4096))
                self.assertEqual((client.seed, client.background), (job["seed"], job["background"]))
                done.set()
                return "local"

            with patch.object(launch_g5, "wake", wake), patch.object(launch_g5.g2_client, "benchmark", bench):
                self.assertEqual(await launch_g5.execute_trial(config, job, route, folder), "local")

        with tempfile.TemporaryDirectory() as root:
            asyncio.run(check(Path(root)))

    def test_result_packaging(self):
        with tempfile.TemporaryDirectory() as root, redirect_stdout(io.StringIO()) as output:
            raw = b'{"status":"G534_REVIEW"}'
            (Path(root) / "summary.json").write_bytes(raw)
            g518_results.main([root, "--g534"])
            archive, manifest = map(Path, output.getvalue().splitlines())
            self.assertEqual(archive.name, "pcp-live-g534-run1-summary.json.xz")
            self.assertEqual(lzma.decompress(archive.read_bytes()), raw)
            self.assertIn(archive.name, manifest.read_text())
