# SPDX-License-Identifier: Apache-2.0
"""CPU replay of real client streams with consecutive MoE mixed steps and decode receipts."""

import io
import json
import lzma
import tempfile
import unittest
from collections import Counter
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

import g5_verify
import g535_model
import g536_run
import g536_verify
import g539_plan
import g539_stats
import g539_verify
import launch_g5
import review_g539
import test_g524
import test_g526
import test_g538
from g5_plan import save, trial_dir, trials
from g536_config import four_streams_only
from test_g5_verify import _load
from test_g531 import _parse
from test_g536 import receipt
from test_g538 import _offline

FLAGS = (*test_g538.FLAGS, "--g539-chunked")


def simulate(root, spec, job):
    # Supply the MoE stream and packed-prefix fixture to the existing chunk replay.
    with patch.object(test_g524, "simulate_width", test_g538.simulate):
        test_g526.simulate(root, spec, job)
    folder = trial_dir(root, job)
    chunks, load = job["chunks"], job["background"]
    size = 8192 // chunks
    graph = receipt(job, spec["g536_mode"] == "graph", four_streams_only(spec))
    graph.update(mixed_tokens=size + load, mixed_steps=[size + load] * chunks)
    save(folder / "g536.json", graph)
    if chunks == 1:
        return

    # The dense replay expands one step into 16-stream/28-layer records.
    # Keep its clocks and token trajectory, adapting rows and BF16 traffic per step.
    for j in range(chunks):
        step = folder / f"chunk-{j}"
        for path in (step / "worker.json", step / "entry.json", *step.glob("helper-*.json")):
            row = _load(path)
            rank = row.get("rank", 0)
            rows = row["route"]["shard"] + (0 if rank else load)
            row["g55"]["rows"] = rows
            row["counts"] = [rows] * 48
            if not rank:
                row.update(
                    scheduled=load + size,
                    decode_lengths=row["decode_lengths"][:load],
                    decode_ids=row["decode_ids"][:load],
                    top1=row["top1"][:load] + row["top1"][16:],
                )
                if job["mode"] == "C":
                    row["g512"]["reference_storage"] = "cpu" if job["prefix_audit"] else "none"
            if job["mode"] == "C":
                kv = (size // 4) * 48 * 2 * 4 * 128 * 2
                row.update(
                    tx_bytes=kv + (8 * size if rank == 0 else 4096 if rank == 3 else 0),
                    rx_bytes=3 * kv + (8 * size if rank else 0) + (4096 if rank != 3 else 0),
                )
            save(path, row)


def replay(root, *flags):
    def deploy(a):
        a.out.mkdir()
        save(a.out / "plan.json", vars(a))
        save(a.out / "commands.json", launch_g5.services(a))
        spec = _load(a.out / "plan.json")
        for job in trials(spec):
            simulate(a.out, spec, job)
            g5_verify.verify_trial(a.out, spec, job)
            g536_verify.check_receipt(trial_dir(a.out, job), spec, job)
        return 0

    with _offline():
        args = _parse(root, *FLAGS, *flags)
        args.dry_run = False
        args.g535_checkpoint = dict(
            **g535_model.EXPECTED,
            dtype="bfloat16",
            expert_parallel=False,
            tp=1,
            prefix_bytes=768 << 20,
            kv_bytes_per_token=98304,
            weight_bytes=61064245248,
            config_sha256="a" * 64,
            checked_max_len=16640,
        )
        if g536_run.compare(args, deploy) != 1:
            raise AssertionError("Expected a G5.39 diagnostic REVIEW")
        return _load(root / "summary.json")


class TestG539(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name) / "run"

    def test_full_matrix(self):
        with _offline():
            args = _parse(self.root, *FLAGS)
            plans = list(g539_plan.deployments(args))
            self.assertEqual([name for name, _ in plans], ["graph-1", "graph-2", "graph-4"])
            self.assertEqual(len({a.nonce for _, a in plans}), 3)
            timed = []
            for _, a in plans:
                jobs = trials(vars(a))
                timed.append(
                    [
                        (t["owner"], t["background"], t["seed"], t["slot"])
                        for t in jobs
                        if not t["warmup"] and not t["prefix_audit"]
                    ]
                )
                self.assertEqual((len(jobs), len(timed[-1]), a.g536_memory["owner_blocks"]), (133, 96, 184))
                self.assertEqual({t["suffix"] for t in jobs}, {8192})
                self.assertEqual({t["chunks"] for t in jobs}, {a.chunks})
                services = launch_g5.services(a)
                flag = "--long-prefill-token-threshold"
                self.assertNotIn(flag, services["prefiller"][0])
                for d in a.devices:
                    cmd = services[f"d{d}"][0]
                    self.assertEqual(cmd[cmd.index("--max-num-batched-tokens") + 1], "8320")
                    self.assertEqual(cmd.count(flag), int(a.chunks > 1))
                    if a.chunks > 1:
                        self.assertEqual(int(cmd[cmd.index(flag) + 1]), 8192 // a.chunks)
            self.assertEqual(timed[1:], [timed[0], timed[0]])

    def test_four_streams_remapped_devices(self):
        with _offline():
            args = _parse(
                self.root, *FLAGS, "--four-streams", "--with-eager", "--devices", "6,7,10,11", "--p-device", "14"
            )
            self.assertEqual(args.g536_memory["owners"], [11])
            plans = g539_plan.deployments(args)
            self.assertEqual(len(plans), 6)
            for name, a in plans:
                jobs = trials(vars(a))
                self.assertEqual({(t["owner"], t["background"], t["suffix"]) for t in jobs}, {(11, 4, 8192)})
                self.assertEqual((len(jobs), sum(t["warmup"] for t in jobs), jobs[-1]["slot"]), (34, 3, "drain"))
                timed = [t for t in jobs if not t["warmup"] and not t["prefix_audit"]]
                self.assertEqual(Counter(t["seed"] for t in timed), dict.fromkeys(range(39987, 39993), 4))
                self.assertEqual(sum(t["slot"] == "audit" and not t["warmup"] for t in jobs), 6)
                services = launch_g5.services(a)
                for d in a.devices:
                    cmd = services[f"d{d}"][0]
                    kv_bytes = int(cmd[cmd.index("--kv-cache-memory-bytes") + 1])
                    self.assertEqual(kv_bytes, (148 if d == 11 else 132) * (12 << 20))
                    graph = name.startswith("graph-") and d == 11
                    self.assertEqual("--compilation-config" in cmd, graph)
                    self.assertEqual("--enforce-eager" in cmd, not graph)
                    if graph:
                        cfg = json.loads(cmd[cmd.index("--compilation-config") + 1])
                        self.assertEqual(cfg["decode_cudagraph_capture_request_sizes"], [4, 5])

    def test_four_streams_replay(self):
        with redirect_stdout(io.StringIO()):
            report = replay(self.root, "--four-streams", "--schedules", "1,4")
        self.assertEqual((report["status"], report["trials"]), ("G539_REVIEW", 68))
        self.assertFalse(report["smoke"])
        self.assertTrue(report["g539_four_streams"])
        rows = list(review_g539.paired_rows(report))
        self.assertEqual(Counter(r["chunks"] for r in rows), {1: 12, 4: 12})
        for row in rows:
            self.assertAlmostEqual(row["mixed_minus_exchange_ms"] + row["exchange_ms"], row["mixed_ms"])
            if row["chunks"] == 1:
                self.assertEqual(row["delta_vs_single_pcp_ms"], 0)
        self.assertEqual(set(report["by_background"]), {"4"})
        block = report["by_background"]["4"]
        self.assertEqual(block["matched_seeds"], list(range(39987, 39993)))
        self.assertEqual(set(block["by_owner"]), {"7"})
        self.assertEqual(block["by_mode"]["graph"]["4"]["vs_single_pcp"]["timing"]["bg_tpot_mean_ms"]["pairs"], 12)
        self.assertIn("vs 1-step PCP4", g539_stats.review(report))
        with self.assertRaises(ValueError):
            g539_stats.review(dict(report, g539_four_streams=False))
        report["execution"]["graph-4"][3]["captured"] = [4, 5, 16, 17]
        with self.assertRaises(ValueError):
            g539_stats.review(report)

    def test_invalid_schedules(self):
        with _offline(), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            _parse(self.root, *FLAGS, "--single-owner")
        for flags in (
            ("--smoke", "--four-streams"),
            ("--schedules", "2,4"),
            ("--schedules", "1,1,2"),
            ("--schedules", "1,3"),
            ("--lengths", "4096"),
            ("--chunks", "4"),
        ):
            with self.subTest(flags=flags), _offline(), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                _parse(self.root, *FLAGS, *flags)

    def test_replay(self):
        with redirect_stdout(io.StringIO()):
            report = replay(self.root, "--smoke", "--with-eager", "--schedules", "4,2,1")
        self.assertEqual((report["status"], report["trials"]), ("G539_SMOKE_REVIEW", 54))
        rows = list(review_g539.paired_rows(report))
        self.assertEqual(Counter(r["mode"] for r in rows), {"graph": 6, "eager": 6})
        self.assertEqual(report["deployment_order"], [f"{m}-{n}" for m in ("graph", "eager") for n in (4, 2, 1)])
        self.assertEqual(
            lzma.decompress(next(self.root.glob("pcp-live-g539_smoke-*.xz")).read_bytes()),
            (self.root / "summary.json").read_bytes(),
        )
        self.assertIn("vs 1-step PCP4", g539_stats.review(report))
        counts = report["execution"]["graph-2"][3]["after"]["5"]
        counts["replays"] -= 1
        with self.assertRaisesRegex(ValueError, "graph replay"):
            g539_stats.review(report)
        counts["replays"] += 1
        seen = set()
        for case in report["cases"]:
            n = case["chunks"]
            seen.add((case["mode"], n))
            for slot, arm in case["arms"].items():
                width = 1 if slot.startswith("native") else 4
                self.assertEqual(arm["reuse_hit"], 16384)
                self.assertEqual(arm["checked_tensors"], n * 96 if slot == "audit" else 0)
                self.assertEqual([s["prefix"] for s in arm["steps"]], [8192 + j * 8192 // n for j in range(n)])
                self.assertEqual([s["shard"] for s in arm["steps"]], [8192 // n // width] * n)
                self.assertAlmostEqual(arm["timing"]["mixed_ms"], sum(s["mixed_ms"] for s in arm["steps"]))
        self.assertEqual(seen, {(mode, n) for mode in ("graph", "eager") for n in (1, 2, 4)})

        folder = self.root / "graph-4"
        spec = _load(folder / "plan.json")
        trial = next(t for t in trials(spec) if t["slot"] == "audit" and not t["warmup"])
        target = trial_dir(folder, trial)
        with _offline():
            self.assertEqual(g539_verify.verify(self.root), report)
            for name, field, value in (
                ("g536", "mixed_steps", [2052] * 3),
                ("g536", "after", {"5": dict(steps=30, replays=30)}),
                ("chunk-1/worker", "chunk_prefix", 8192),
                ("chunk-2/worker", "reuse_hit", 12288),
                ("chunk-3/worker", "counts", [516] * 28),
            ):
                path = target / f"{name}.json"
                row = _load(path)
                with self.subTest(name=name, field=field):
                    save(path, dict(row, **{field: value}))
                    try:
                        with self.assertRaises(ValueError):
                            if name == "g536":
                                g536_verify.check_receipt(target, spec, trial)
                            else:
                                g5_verify.verify_trial(folder, spec, trial)
                    finally:
                        save(path, row)
            # Comparing graph with Eager may normalize graph flags and the step cap only.
            path = self.root / "eager-2" / "commands.json"
            commands = _load(path)
            cmd = commands["d7"][0]
            cmd[cmd.index("--seed") + 1] = "0"
            save(path, commands)
            with self.assertRaises(ValueError):
                g539_verify.verify(self.root)
