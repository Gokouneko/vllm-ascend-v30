# SPDX-License-Identifier: Apache-2.0
"""Exercise the trigger matrix, assistant endpoints and paired report without NPUs."""

import asyncio
import io
import json
import lzma
import sys
import tempfile
import unittest
from collections import Counter
from contextlib import redirect_stderr, redirect_stdout
from itertools import permutations, product
from pathlib import Path
from unittest.mock import patch

import g59_inputs
import g538_verify
import g540_followup
import g540_stats
import g540_verify
import launch_g5
import test_g538
from g1_verify import digest
from g5_plan import resolve, save, topology, trial_dir, trials
from test_g531 import _parse
from test_g540_client import simulate_helpers

FLAGS = (*test_g538.FLAGS, "--g540-load")
SITE = ("--devices", "6,7,10,11", "--p-device", "14", "--port", "19100", "--link-port", "31587")


def replay(root, *flags):
    owner = test_g538.simulate

    def simulate(folder, spec, trial):
        owner(folder, spec, trial)
        path = trial_dir(folder, trial)
        rows = [json.loads(s) for s in (path / "requests.jsonl").read_text().splitlines()]
        append = next(r for r in rows if r["turn"] == "append")
        simulate_helpers(path, spec, trial, append)
        g540_verify.check_helpers(path, spec, trial, append)

    with patch.object(test_g538, "simulate", simulate), redirect_stdout(io.StringIO()):
        return test_g538.replay(root, "--g540-load", *flags)


class TestG540(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name) / "run"
        path = patch.object(sys, "path", sys.path[:])
        path.start()
        self.addCleanup(path.stop)

    def test_plan(self):
        args = _parse(self.root, *FLAGS, *SITE)
        jobs = trials(vars(args))
        self.assertEqual(len(jobs), 892)
        self.assertEqual((args.g536_memory["owners"], args.g536_memory["owner_blocks"]), ([11], 200))
        self.assertEqual(args.owner_loads, [2, 24, 32])
        self.assertEqual(args.helper_loads, [0, 4, 16])
        self.assertEqual(args.budget, 4224)
        self.assertEqual({t["owner"] for t in jobs}, {11})
        self.assertEqual([t["port"] for t in jobs], list(range(31587, 31587 + len(jobs))))
        self.assertEqual([t["index"] for t in jobs], list(range(len(jobs))))
        self.assertEqual(jobs[-1]["slot"], "drain")
        self.assertEqual(jobs[-1]["helper_load"], 0)
        for key in ("native1", "pcp1", "pcp2", "native2", "audit"):
            cells = Counter(
                (t["suffix"], t["background"], t["helper_load"], t["seed"])
                for t in jobs
                if t["slot"] == key and not t["warmup"]
            )
            self.assertEqual(cells, Counter(product((2048, 3072, 4096), (2, 24, 32), (0, 4, 16), range(39987, 39993))))
        longer = _parse(self.root, *FLAGS, *SITE, "--owner-loads", "4,16", "--lengths", "6144", "--helper-loads", "1,4")
        self.assertEqual((longer.g536_memory["owner_blocks"], len(trials(vars(longer)))), (168, 133))

    def test_peak_smoke_matches_full_deployment(self):
        for flags, owners, blocks, smoke_count, total in (
            ((), [2, 24, 32], 200, 25, 892),
            (("--owner-loads", "2,24"), [2, 24], 176, 17, 595),
            (("--owner-loads", "32"), [32], 200, 9, 298),
        ):
            with self.subTest(owners=owners):
                base = (*FLAGS, *SITE, "--fixed-reuse", *flags)
                smoke = _parse(self.root, *base, "--smoke", "--helper-loads", "16")
                full = _parse(self.root, *base)
                self.assertEqual(smoke.owner_loads, owners)
                self.assertEqual(smoke.g536_memory["owner_blocks"], blocks)
                self.assertEqual(smoke.g536_memory, full.g536_memory)
                self.assertEqual(smoke.budget, full.budget)
                self.assertEqual(launch_g5.services(smoke), launch_g5.services(full))
                for args, count in ((smoke, smoke_count), (full, total)):
                    jobs = trials(vars(args))
                    self.assertEqual(len(jobs), count)
                    first = jobs[0]
                    self.assertEqual(
                        (first["background"], first["suffix"], first["helper_load"]), (max(owners), 4096, 16)
                    )

    def test_optional_helper_loads_and_rotation(self):
        for loads in ((0, 1, 4), (1, 2, 4), (4, 6, 8), (0, 4, 16), (1, 8, 24), (0, 1, 4, 8, 16, 24)):
            args = _parse(
                self.root,
                *FLAGS,
                *SITE,
                "--lengths",
                "4096",
                "--owner-loads",
                "32",
                "--helper-loads",
                ",".join(map(str, loads)),
            )
            jobs = trials(vars(args))
            first = {}
            for job in jobs:
                if job["slot"] == "audit" and not job["warmup"]:
                    first.setdefault(job["seed"], job["helper_load"])
            self.assertEqual(Counter(first.values()), {n: 6 // len(loads) for n in loads})
            self.assertEqual(jobs[0]["helper_load"], max(loads))
            self.assertEqual(args.g536_memory["helper_blocks"], 132)
            self.assertEqual(len(jobs), 33 * len(loads) + 1)

    def test_five_stream_boundary_order_and_budget(self):
        base = (*FLAGS, *SITE, "--owner-loads", "24", "--lengths", "4096", "--answer-reuse", "--helper-loads")
        original = _parse(self.root, *base, "4,6,8")
        expanded = _parse(self.root, *base, "4,5,6,8")
        self.assertEqual(launch_g5.services(original), launch_g5.services(expanded))
        self.assertEqual(original.g536_memory, expanded.g536_memory)
        self.assertEqual(len(trials(vars(_parse(self.root, *base, "5")))), 34)
        jobs = trials(vars(expanded))
        self.assertEqual(len(jobs), 133)
        self.assertEqual(jobs[0]["helper_load"], 8)
        orders = {}
        for job in jobs:
            if job["slot"] == "audit" and not job["warmup"]:
                orders.setdefault(job["seed"], []).append(job["helper_load"])
        self.assertEqual(len(orders), 6)
        for order in orders.values():
            self.assertEqual(sorted(order), [4, 5, 6, 8])
        for a, b in product((4, 5, 6, 8), repeat=2):
            if a < b:
                self.assertEqual(sum(row.index(a) < row.index(b) for row in orders.values()), 3)

    def test_confirm5_schedule_and_archived_order(self):
        flags = (*FLAGS, *SITE, "--owner-loads", "24", "--lengths", "4096", "--helper-loads", "4,5,6")
        baseline = _parse(self.root, *flags, "--answer-reuse")
        shards = Counter()
        for seed in (49986, 59988):
            args = _parse(self.root, *flags, "--answer-reuse", "--seed", str(seed))
            self.assertEqual(args.g536_memory, baseline.g536_memory)
            jobs = trials(vars(args))
            self.assertEqual((len(jobs), jobs[0]["seed"], jobs[-1]["seed"]), (100, seed, seed + 7))
            groups = {}
            for job in jobs:
                if not job["warmup"] and job["slot"] != "drain":
                    groups.setdefault((job["seed"], job["helper_load"]), {})[job["slot"]] = job
            orders, cases = {}, []
            for (key, h), arms in groups.items():
                orders.setdefault(key, []).append(h)
                order = "ABBA" if next(iter(arms)) == "native1" else "BAAB"
                self.assertEqual(order == "ABBA", (key % 2 == 1) == (seed == 49986))
                cases.append(dict(iteration=key - seed, suffix=4096, helper_load=h, order=order, arms=arms))
            self.assertEqual(sorted(orders), list(range(seed + 1, seed + 7)))
            self.assertEqual(set(map(tuple, orders.values())), set(permutations([4, 5, 6])))
            shards.update(key % 4 for key in orders)
            report = dict(warmup=[jobs[0]], drain=[jobs[-1]], cases=cases)
            g540_stats._check_holdout(report, seed)
            cases[0], cases[1] = cases[1], cases[0]
            with self.assertRaisesRegex(ValueError, "timing order"):
                g540_stats._check_holdout(report, seed)
        self.assertEqual(shards, {i: 3 for i in range(4)})
        for extra in (
            ("--seed", "49986"),
            ("--answer-reuse", "--seed", "49985"),
            ("--answer-reuse", "--seed", "49986", "--smoke"),
        ):
            with self.assertRaises(SystemExit), redirect_stderr(io.StringIO()):
                _parse(self.root, *flags, *extra)

    def test_validation_grid_reverses_three_hour_arm_order(self):
        base = (*FLAGS, *SITE, "--answer-reuse")
        for load in ("32", "24"):
            flags = (*base, "--owner-loads", load)
            old = _parse(self.root, *flags, "--helper-loads", "2,4", "--lengths", "2048,3072,4096")
            new = _parse(self.root, *flags, "--helper-loads", "2,4,5", "--lengths", "3072,4096", "--seed", "69988")
            # The base seed is also passed to vLLM at startup.
            with patch.object(new, "seed", old.seed):
                self.assertEqual(launch_g5.services(new), launch_g5.services(old))
            self.assertEqual(new.g536_memory, old.g536_memory)
            first = {}
            for t in trials(vars(old)):
                if not t["warmup"] and t["slot"] != "drain":
                    first.setdefault((t["iteration"], t["suffix"]), t["slot"])
            jobs = trials(vars(new))
            self.assertEqual(len(jobs), 199)
            groups = {}
            for t in jobs:
                if not t["warmup"] and t["slot"] != "drain":
                    self.assertEqual(t["seed"], 69988 + t["iteration"])
                    groups.setdefault((t["iteration"], t["suffix"], t["helper_load"]), {})[t["slot"]] = t
            cases, orders = [], {}
            for (i, u, h), arms in groups.items():
                self.assertNotEqual(first[i, u], next(iter(arms)))
                orders.setdefault((i, u), []).append(h)
                order = "ABBA" if next(iter(arms)) == "native1" else "BAAB"
                cases.append(dict(iteration=i, suffix=u, helper_load=h, order=order, arms=arms))
            for u in (3072, 4096):
                self.assertEqual({tuple(orders[i, u]) for i in range(1, 7)}, set(permutations([2, 4, 5])))
            report = dict(warmup=[jobs[0]], drain=[jobs[-1]], cases=cases)
            g540_stats._check_holdout(report, 69988)
            cases[0]["suffix"] = 4096
            with self.assertRaisesRegex(ValueError, "timing order"):
                g540_stats._check_holdout(report, 69988)
        for load, helpers, lengths in (
            ("24,32", "2,4,5", "3072,4096"),
            ("32", "2,4", "3072,4096"),
            ("24", "2,4,5", "4096"),
        ):
            with self.assertRaises(SystemExit), redirect_stderr(io.StringIO()):
                _parse(
                    self.root,
                    *base,
                    "--owner-loads",
                    load,
                    "--helper-loads",
                    helpers,
                    "--lengths",
                    lengths,
                    "--seed",
                    "69988",
                )

    def test_evening_mirrors_only_timing_arms(self):
        reverse = "--g540-reverse-arms"
        for load in ("24", "32"):
            flags = (
                *FLAGS,
                *SITE,
                "--answer-reuse",
                "--owner-loads",
                load,
                "--helper-loads",
                "2,4,5",
                "--lengths",
                "3072,4096",
            )
            first = _parse(self.root, *flags, "--seed", "69988")
            second = _parse(self.root, *flags, "--seed", "69988", reverse)
            self.assertEqual(launch_g5.services(first), launch_g5.services(second))
            self.assertEqual(first.g536_memory, second.g536_memory)
            normal, mirror = trials(vars(first)), trials(vars(second))
            self.assertEqual((len(normal), len(mirror)), (199, 199))
            groups = {}
            for left, right in zip(normal, mirror):
                if left["warmup"] or left["slot"] in ("audit", "drain"):
                    self.assertEqual(left, right)
                else:
                    for key in ("index", "port", "owner", "seed", "iteration", "suffix", "background", "helper_load"):
                        self.assertEqual(left[key], right[key])
                    opposite = "native" if left["slot"].startswith("pcp") else "pcp"
                    self.assertEqual(right["slot"], opposite + left["slot"][-1])
                if not right["warmup"] and right["slot"] != "drain":
                    key = right["iteration"], right["suffix"], right["helper_load"]
                    groups.setdefault(key, {})[right["slot"]] = right
            cases = []
            for (i, u, h), arms in groups.items():
                order = "ABBA" if next(iter(arms)) == "native1" else "BAAB"
                cases.append(dict(iteration=i, suffix=u, helper_load=h, order=order, arms=arms))
            report = dict(warmup=[mirror[0]], drain=[mirror[-1]], cases=cases, g540_reverse_arms=True)
            g540_stats._check_holdout(report, 69988)
            del report["g540_reverse_arms"]
            with self.assertRaisesRegex(ValueError, "timing order"):
                g540_stats._check_holdout(report, 69988)
            with self.assertRaises(SystemExit), redirect_stderr(io.StringIO()):
                _parse(self.root, *flags, reverse)
        with self.assertRaises(SystemExit), redirect_stderr(io.StringIO()):
            _parse(self.root, *test_g538.FLAGS, reverse)

    def test_3072_matches_three_hour_capacity_and_reverses_order(self):
        common = (*FLAGS, *SITE, "--answer-reuse", "--owner-loads", "32")
        short = (*common, "--helper-loads", "4,5", "--lengths", "3072")
        old = _parse(self.root, *common, "--helper-loads", "2,4", "--lengths", "2048,3072,4096")
        paired = _parse(self.root, *short, "--g540-match-3h")
        plain = _parse(self.root, *short)
        self.assertEqual((plain.budget, plain.g536_memory["owner_blocks"]), (3200, 192))
        self.assertEqual((paired.budget, paired.g536_memory["owner_blocks"]), (4224, 200))
        self.assertEqual(launch_g5.services(paired), launch_g5.services(old))
        jobs = trials(vars(paired))
        self.assertEqual((len(jobs), {t["suffix"] for t in jobs}), (67, {3072}))
        self.assertEqual((jobs[-1]["slot"], jobs[-1]["helper_load"]), ("drain", 0))
        old_first = {}
        for t in trials(vars(old)):
            if t["suffix"] == 3072 and t["helper_load"] == 4 and not t["warmup"]:
                old_first.setdefault(t["seed"], t["slot"])
        groups = {}
        for t in jobs:
            if not t["warmup"] and t["slot"] != "drain":
                groups.setdefault((t["seed"], t["helper_load"]), {})[t["slot"]] = t
        self.assertEqual([h for _, h in groups], [4, 5, 5, 4, 5, 4, 4, 5, 4, 5, 5, 4])
        cases = []
        for (seed, h), arms in groups.items():
            first = next(iter(arms))
            self.assertNotEqual(first, old_first[seed])
            order = "ABBA" if first == "native1" else "BAAB"
            cases.append(dict(iteration=seed - 39986, suffix=3072, helper_load=h, order=order, arms=arms))
        report = dict(g540_match_3h=True, warmup=[jobs[0]], cases=cases, drain=[jobs[-1]])
        g540_stats._check_holdout(report, 39986)
        cases[0]["order"] = "BAAB"
        with self.assertRaisesRegex(ValueError, "timing order"):
            g540_stats._check_holdout(report, 39986)
        for extra in (("--owner-loads", "24"), ("--lengths", "4096"), ("--helper-loads", "4"), ("--smoke",)):
            with self.assertRaises(SystemExit), redirect_stderr(io.StringIO()):
                _parse(self.root, *short, "--g540-match-3h", *extra)

    def test_low_helper_sweep(self):
        base = (*FLAGS, *SITE, "--owner-loads", "24", "--lengths", "4096", "--fixed-reuse")
        smoke = _parse(self.root, *base, "--smoke", "--helper-loads", "4")
        full = _parse(self.root, *base, "--helper-loads", "1,2,4")
        self.assertEqual(launch_g5.services(smoke), launch_g5.services(full))
        self.assertEqual(smoke.g536_memory, full.g536_memory)
        self.assertEqual((full.g536_memory["owner_blocks"], full.g536_memory["helper_blocks"]), (176, 132))
        self.assertEqual(len(trials(vars(smoke))), 9)
        jobs = trials(vars(full))
        self.assertEqual(len(jobs), 100)
        timed = [j for j in jobs if not j["warmup"] and not j["prefix_audit"]]
        self.assertEqual(Counter(j["helper_load"] for j in timed), {1: 24, 2: 24, 4: 24})

    def test_owner_loads_and_graph_sizes(self):
        for options, loads, sizes, count in (
            ((), [2, 24, 32], [2, 3, 24, 25, 32, 33], 298),
            (("--smoke",), [2, 24, 32], [2, 3, 24, 25, 32, 33], 73),
            (("--owner-loads", "4,16"), [4, 16], [4, 5, 16, 17], 199),
            (("--smoke", "--owner-loads", "4"), [4], [4, 5], 25),
            (("--owner-loads", "2,16"), [2, 16], [2, 3, 16, 17], 199),
            (("--smoke", "--owner-loads", "2,8,16"), [2, 8, 16], [2, 3, 8, 9, 16, 17], 73),
            (("--smoke", "--owner-loads", "2,16,24,32"), [2, 16, 24, 32], [2, 3, 16, 17, 24, 25, 32, 33], 97),
        ):
            with self.subTest(options=options):
                args = _parse(self.root, *FLAGS, *SITE, "--lengths", "4096", *options)
                jobs = trials(vars(args))
                self.assertEqual(len(jobs), count)
                self.assertEqual(
                    {(t["background"], t["helper_load"]) for t in jobs if t["slot"] == "audit" and not t["warmup"]},
                    set(product(loads, (0, 4, 16))),
                )
                services = launch_g5.services(args)
                cmd = services["d11"][0]
                config = json.loads(cmd[cmd.index("--compilation-config") + 1])
                self.assertEqual(config["decode_cudagraph_capture_request_sizes"], sizes)
                budget = 4096 + 128 if max(loads) >= 24 else 8192
                self.assertEqual(args.budget, budget)
                for name in ("prefiller", "d6", "d7", "d10", "d11"):
                    service = services[name][0]
                    slots = max(24, max(loads) + 1) if name == "d11" else 24
                    self.assertEqual(int(service[service.index("--max-num-seqs") + 1]), slots)
                    self.assertEqual(
                        int(service[service.index("--max-num-batched-tokens") + 1]),
                        8192 if name == "prefiller" else budget,
                    )
                for device in ("d6", "d7", "d10"):
                    self.assertIn("--enforce-eager", services[device][0])
                    self.assertNotIn("--compilation-config", services[device][0])

    def test_bad_options(self):
        for extra in (
            ("--owner-loads", ""),
            ("--owner-loads", "2,2"),
            ("--owner-loads", "16,2"),
            ("--owner-loads", "1"),
            ("--owner-loads", "25"),
            ("--owner-loads", "40"),
            ("--owner-loads", "32,24"),
            ("--helper-loads", "1,1"),
            ("--helper-loads", "-1"),
            ("--helper-loads", "4,0"),
            ("--helper-loads", "25"),
            ("--helper-loads", "16,8"),
            ("--answer-reuse", "--fixed-reuse"),
            ("--g539-chunked",),
            ("--lengths", "8192"),
            ("--four-streams",),
            ("--chunks", "2"),
            ("--background", "8"),
            ("--smoke", "--single-owner"),
        ):
            with self.subTest(extra=extra), self.assertRaises(SystemExit), redirect_stderr(io.StringIO()):
                _parse(self.root, *FLAGS, *extra)
        with self.assertRaises(SystemExit), redirect_stderr(io.StringIO()):
            _parse(self.root, *test_g538.FLAGS, "--helper-loads", "1")
        with self.assertRaises(SystemExit), redirect_stderr(io.StringIO()):
            _parse(self.root, *test_g538.FLAGS, "--owner-loads", "2,16")
        with self.assertRaises(SystemExit), redirect_stderr(io.StringIO()):
            _parse(self.root, *test_g538.FLAGS, "--fixed-reuse")
        with self.assertRaises(SystemExit), redirect_stderr(io.StringIO()):
            _parse(self.root, *test_g538.FLAGS, "--answer-reuse")

    def test_launch_binds_both_arms_to_same_helpers(self):
        a = _parse(self.root, *FLAGS, *SITE, "--smoke")
        spec, pool = vars(a), topology(vars(a))

        async def run(trial):
            route = resolve(pool, trial, trial["suffix"])
            path = trial_dir(a.out, trial)
            path.mkdir(parents=True)
            gate = asyncio.Event()

            async def wake(args, job, device, folder):
                save(folder / f"join-{device}.json", {})
                await gate.wait()

            async def owner(client, mode, folder, **kwargs):
                self.assertEqual((client.port, client.helper_load), (19107, 16))
                self.assertEqual(client.g540_helpers, {6: 19100, 7: 19103, 10: 19105})
                self.assertEqual(len(client.helper_wakes), 3 if mode == "C" else 0)
                gate.set()
                await asyncio.gather(*client.helper_wakes)
                return ["ok"]

            with patch.object(launch_g5, "wake", wake), patch.object(launch_g5.g2_client, "benchmark", owner):
                return await launch_g5.execute_trial(a, trial, route, path)

        for trial in trials(spec)[:2]:
            self.assertEqual(asyncio.run(run(trial)), ["ok"])

    def test_smoke_rebuild_and_reject_wrong_helper(self):
        report = replay(self.root, "--smoke", "--helper-loads", "16", "--fixed-reuse")
        self.assertEqual((report["status"], report["trials"]), ("G540_SMOKE_REVIEW", 25))
        self.assertEqual(report["owner_loads"], [2, 24, 32])
        self.assertEqual(report["helper_loads"], [16])
        for case in report["cases"]:
            for arm in case["arms"].values():
                self.assertEqual(len(arm["helper_streams"]), 48)
                self.assertEqual(len(arm["helper_probes"]), 3)
        self.assertEqual(report["execution"][0]["mixed_tokens"], 4096 + 32)
        self.assertIn("smoke", g540_stats.review(report))
        with self.assertRaisesRegex(ValueError, "membership"):
            report["warmup"][0]["arms"]["native1"]["helper_probes"].pop()
            g540_stats.review(report)
        folder = self.root / "graph"
        spec = json.loads((folder / "plan.json").read_text())
        path = trial_dir(folder, trials(spec)[1]) / "g540-6.json"
        receipt = json.loads(path.read_text())
        with test_g538._offline():
            with self.assertRaises(ValueError):
                g538_verify.verify(self.root)
            save(path, dict(receipt, device=7))
            with self.assertRaisesRegex(ValueError, "helper decode"):
                g540_verify.verify(self.root)
            save(path, dict(receipt, resume_ns=receipt["start_ns"]))
            with self.assertRaisesRegex(ValueError, "outside"):
                g540_verify.verify(self.root)

    def test_legacy_formal_replay(self):
        report = replay(self.root, "--owner-loads", "4,16", "--lengths", "2048", "--helper-loads", "1")
        self.assertEqual((report["status"], report["trials"]), ("G540_REVIEW", 67))
        self.assertEqual((report["timing_trials"], report["audit_trials"]), (48, 12))
        saved = self.root / "pcp-live-g540-run1-summary.json.xz"
        self.assertEqual(json.loads(lzma.decompress(saved.read_bytes())), report)
        self.assertEqual(report["owner_loads"], [4, 16])
        self.assertTrue(all("npu_memory" not in row for row in report["execution"]))
        table = g540_stats.review(report)
        self.assertIn("TPOT", table)
        self.assertIn("TPOT", g540_stats.review(json.loads(json.dumps(report, sort_keys=True))))
        legacy = dict(report)
        del legacy["owner_loads"]
        legacy.pop("fixed_reuse", None)
        self.assertEqual(g540_stats.review(legacy), table)
        with self.assertRaises(ValueError):
            g540_stats.review(dict(legacy, fixed_reuse=True))
        for block in report["by_background"].values():
            cell = block["by_helper_load"]["1"]["by_length"]["2048"]
            self.assertEqual(cell["net_saved_stream_ms_per_token"]["n"], 6)
            self.assertEqual(set(cell["helpers"]["by_device"]), {"4", "5", "6"})

    def test_fixed_reuse_with_idle_and_busy_helpers(self):
        # A reuse answer emitted in the 32-token reply is not part of the fixed follow-up.
        with patch("g59_inputs.contains_answer", side_effect=lambda model, ids, answer: len(ids) == 32):
            report = replay(
                self.root,
                "--smoke",
                "--fixed-reuse",
                "--owner-loads",
                "24",
                "--lengths",
                "2048",
                "--helper-loads",
                "0,4",
            )
        self.assertIs(report["fixed_reuse"], True)
        self.assertEqual(report["trials"], 17)
        self.assertIn("fixed follow-up", g540_stats.review(report))
        self.assertEqual({c["helper_load"] for c in report["cases"]}, {0, 4})
        directory = self.root / "graph"
        spec = json.loads((directory / "plan.json").read_text())
        with test_g538._offline():
            task = g59_inputs.for_run(spec, report["cases"][0]["seed"], 2048)
            answers = task["answers"]
            with patch("g540_followup._number", return_value=answers["reuse"]):
                results = g540_followup.inspect(self.root)
            self.assertEqual(len(results), 2)
            for row in results:
                for mode in ("B1", "PCP4"):
                    self.assertEqual(row[mode], {"correct": 2})
            self.assertEqual(g540_followup.classify(answers["append"], answers), "previous_answer")
            self.assertEqual(g540_followup.classify("", answers), "no_number_before_eos")
            with patch("g540_followup._number", return_value="12"), self.assertRaisesRegex(ValueError, "score"):
                g540_followup.inspect(self.root)
        jobs = trials(spec)
        hashes = set()
        for case in report["cases"]:
            for arm in case["arms"].values():
                path = trial_dir(directory, jobs[arm["index"]]) / "requests.jsonl"
                rows = [json.loads(line) for line in path.read_text().splitlines()]
                turns = {r["turn"]: r for r in rows if r["turn"] != "bg"}
                prompt = turns["reuse"]["prompt_ids"]
                self.assertEqual(prompt[:10240], turns["append"]["prompt_ids"])
                self.assertEqual(prompt[10240:-96], [ord("-")] * 32)
                self.assertNotEqual(prompt[10240:-96], turns["append"]["output_ids"])
                self.assertEqual(arm["readback"]["reuse_hit"], 10240)
                self.assertEqual(arm["reuse_prompt_sha256"], digest(prompt))
                self.assertTrue(arm["append_emitted_reuse_answer"])
                self.assertFalse(arm["reuse_leaked"])
                hashes.add(arm["reuse_prompt_sha256"])
            cell = report["by_background"]["24"]["by_helper_load"][str(case["helper_load"])]["by_length"]["2048"]
            score = cell["paired_scores"]["reuse"]
            self.assertEqual((score["n"], score["excluded"], score["both_correct"]), (2, 0, 2))
        self.assertEqual(len(hashes), 1)
        arm = report["cases"][0]["arms"]["pcp1"]
        with patch.dict(arm, reuse_prompt_sha256="0" * 64), self.assertRaises(ValueError):
            g540_stats.review(report)
        with patch.dict(arm["readback"], reuse_hit=8192), self.assertRaises(ValueError):
            g540_stats.review(report)
        del report["fixed_reuse"]
        with self.assertRaises(ValueError):
            g540_stats.review(report)

    def test_normalized_followup_replay(self):
        args = ("--owner-loads", "24", "--lengths", "4096", "--helper-loads", "6", "--smoke", "--answer-reuse")
        with patch("g519_tokens._number", return_value="000001"):
            report = replay(self.root, *args)
        self.assertTrue(report["answer_reuse"])
        self.assertFalse(report["fixed_reuse"])
        self.assertIn("generated answer only", g540_stats.review(report))
        folder = self.root / "graph"
        plan = json.loads((folder / "plan.json").read_text())
        jobs = trials(plan)
        for arm in report["cases"][0]["arms"].values():
            path = trial_dir(folder, jobs[arm["index"]]) / "requests.jsonl"
            turns = {r["turn"]: r for r in map(json.loads, path.read_text().splitlines())}
            prompt = turns["reuse"]["prompt_ids"]
            self.assertEqual(prompt[:12288], turns["append"]["prompt_ids"])
            self.assertEqual(prompt[12288:-96], list(map(ord, " 000001.\n" + "-" * 23)))
            self.assertEqual(arm["reuse_prompt_sha256"], digest(prompt))
            self.assertEqual(len(arm["helper_streams"]), 18)
        with self.assertRaisesRegex(ValueError, "protocol"):
            g540_stats.review(dict(report, answer_reuse=False, fixed_reuse=True))
        with self.assertRaisesRegex(ValueError, "controlled reuse"):
            report["cases"][0]["arms"]["native1"]["reuse_prompt_sha256"] = "f" * 64
            g540_stats.review(report)

    def test_8192_profiles(self):
        flags = (*FLAGS, *SITE, "--answer-reuse", "--lengths", "8192")
        for load, helpers, blocks in ((4, "1,2", 148), (32, "4,5", 232)):
            args = _parse(self.root, *flags, "--owner-loads", str(load), "--helper-loads", helpers)
            jobs = trials(vars(args))
            self.assertEqual((len(jobs), args.budget, args.g538_max_len), (67, 8320, 16640))
            self.assertEqual((args.g536_memory["owner_blocks"], args.g536_memory["helper_blocks"]), (blocks, 132))
            self.assertEqual({t["suffix"] for t in jobs}, {8192})
            self.assertEqual([t["index"] for t in jobs], list(range(67)))
            a, b = args.helper_loads
            self.assertEqual([t["helper_load"] for t in jobs[6:-1:5]], [a, b, b, a, b, a, a, b, a, b, b, a])
            self.assertEqual([t["slot"] for t in jobs[6:-1:5]], ["native1", "native1", "pcp1", "pcp1"] * 3)
            self.assertTrue(all(resolve(topology(vars(args)), t, 8192).shard == 2048 for t in jobs if t["mode"] == "C"))
            if load == 4:
                baseline = _parse(self.root, *test_g538.FLAGS, *SITE, "--four-streams", "--lengths", "8192")
                self.assertEqual(launch_g5.services(args), launch_g5.services(baseline))

    def test_8192_eight_stream_profile(self):
        flags = ("--owner-loads", "8", "--lengths", "8192", "--helper-loads", "2,3,4", "--answer-reuse")
        args = _parse(self.root, *FLAGS, *SITE, *flags)
        jobs = trials(vars(args))
        self.assertEqual((len(jobs), args.budget, args.g538_max_len), (100, 8320, 16640))
        self.assertEqual((args.g536_memory["owner_blocks"], args.g536_memory["helper_blocks"]), (160, 132))
        self.assertEqual([j["helper_load"] for j in jobs[:9:3]], [4, 3, 2])
        self.assertEqual([j["index"] for j in jobs], list(range(100)))
        self.assertTrue(all(resolve(topology(vars(args)), j, 8192).shard == 2048 for j in jobs if j["mode"] == "C"))
        report = replay(self.root, *flags)
        self.assertEqual((report["timing_trials"], report["audit_trials"], report["drain_trials"]), (72, 18, 1))
        self.assertIn("Owner after background drain", g540_stats.review(report))
        self.assertEqual(len(g540_stats.helper_impact(report).splitlines()), 12)
        self.assertEqual(len(g540_stats.seed_impact(report).splitlines()), 21)
        for row in report["execution"]:
            self.assertEqual((row["mixed_tokens"], row["captured"], row["after"]["9"]["replays"]), (8200, [8, 9], 31))
        orders = {}
        for case in report["cases"]:
            orders.setdefault(case["seed"], []).append(case["helper_load"])
            self.assertEqual(len(case["history_and_first4_background_sha256"]), 64)
            for arm in case["arms"].values():
                self.assertEqual(arm["readback"]["reuse_hit"], 16384)
                self.assertEqual(len(arm["helper_streams"]), 3 * case["helper_load"])
        self.assertEqual(list(orders), list(range(39987, 39993)))
        self.assertEqual(set(map(tuple, orders.values())), set(permutations((2, 3, 4))))
        cases = report["cases"]
        cases[0], cases[1] = cases[1], cases[0]
        with self.assertRaisesRegex(ValueError, "timing order"):
            g540_stats._check_holdout(report, 39986)

    def test_8192_busy_helpers_replay(self):
        report = replay(self.root, "--owner-loads", "4", "--lengths", "8192", "--helper-loads", "1,2", "--answer-reuse")
        self.assertEqual((report["trials"], report["timing_trials"], report["audit_trials"]), (67, 48, 12))
        self.assertIn("Owner after background drain", g540_stats.review(report))
        self.assertEqual(len(g540_stats.seed_impact(report).splitlines()), 15)
        for row in report["execution"]:
            self.assertEqual((row["mixed_tokens"], row["captured"], row["max_num_seqs"]), (8196, [4, 5], 24))
        for case in report["cases"]:
            for arm in case["arms"].values():
                self.assertEqual(arm["readback"]["reuse_hit"], 16384)
                self.assertEqual(len(arm["helper_streams"]), 3 * case["helper_load"])
        with self.assertRaisesRegex(ValueError, "long-context"):
            g540_stats.review(dict(report, max_model_len=16384))
        with patch.dict(report["execution"][0], npu_memory={}), self.assertRaisesRegex(ValueError, "owner memory"):
            g540_stats.review(report)
        with patch.dict(report["execution"][0], mixed_tokens=4100), self.assertRaises(ValueError):
            g540_stats.review(report)

    def test_high_owner_replay(self):
        for load, options, count, blocks in ((24, ("--smoke",), 9, 160), (32, (), 34, 184)):
            with self.subTest(load=load):
                root = self.root.parent / str(load)
                report = replay(root, *options, "--owner-loads", str(load), "--lengths", "2048", "--helper-loads", "0")
                self.assertEqual(report["status"], "G540_SMOKE_REVIEW" if options else "G540_REVIEW")
                self.assertEqual(
                    (report["trials"], report["owner_loads"], report["helper_loads"]), (count, [load], [0])
                )
                self.assertEqual((report["budget"], report["memory"]["owner_blocks"]), (2176, blocks))
                self.assertIn("TPOT", g540_stats.review(report))
                for row in report["execution"]:
                    self.assertEqual(row["captured"], [load, load + 1])
                    self.assertEqual(
                        (row["max_num_seqs"], row["budget"], row["mixed_tokens"]), (load + 1, 2176, load + 2048)
                    )
                    self.assertEqual(row["npu_memory"]["free_bytes"], 780 << 20)
                with self.assertRaises(ValueError):
                    g540_stats.review(dict(report, budget=8192))
                for key, bad in (("max_num_seqs", load), ("budget", 8192), ("npu_memory", {})):
                    with (
                        self.subTest(key=key),
                        patch.dict(report["execution"][0], {key: bad}),
                        self.assertRaises(ValueError),
                    ):
                        g540_stats.review(report)
                commands_path = root / "graph" / "commands.json"
                commands = json.loads(commands_path.read_text())
                owner = commands[f"d{report['devices'][-1]}"][0]
                owner[owner.index("--max-num-seqs") + 1] = str(load)
                save(commands_path, commands)
                with test_g538._offline(), self.assertRaises(ValueError):
                    g540_verify.verify(root)

    def test_owner_load_replay(self):
        for options, loads, sizes, count, label in (
            (("--smoke", "--owner-loads", "2", "--helper-loads", "0,4"), [2], [2, 3], 17, "G540_SMOKE_REVIEW"),
            (
                ("--owner-loads", "2,16", "--lengths", "4096", "--helper-loads", "1"),
                [2, 16],
                [2, 3, 16, 17],
                67,
                "G540_REVIEW",
            ),
        ):
            with self.subTest(options=options):
                report = replay(self.root.parent / label, *options)
                self.assertEqual((report["status"], report["trials"]), (label, count))
                self.assertEqual(report["owner_loads"], loads)
                self.assertEqual(set(report["by_background"]), set(map(str, loads)))
                self.assertTrue(all(row["captured"] == sizes for row in report["execution"]))
                self.assertIn("TPOT", g540_stats.review(report))
                with self.assertRaises(ValueError):
                    g540_stats.review(dict(report, owner_loads=[4] if report["smoke"] else [4, 16]))
                with self.assertRaises(ValueError):
                    report["execution"][0]["captured"] = [4, 5]
                    g540_stats.review(report)
