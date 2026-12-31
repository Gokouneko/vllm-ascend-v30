# SPDX-License-Identifier: Apache-2.0
"""CPU replay of the ACLGraph append-length sweep, including real G2 client streams."""

import io
import json
import lzma
import sys
import tempfile
import unittest
from collections import Counter
from contextlib import contextmanager, redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

import g5_verify
import g59_inputs
import g535_model
import g536_run
import g536_verify
import g538_stats
import g538_verify
import launch_g5
import review_g538
from g5_plan import resolve, save, topology, trial_dir, trials
from g536_config import four_streams_only
from test_g3_sizes import KV_MIB
from test_g5_verify import _load
from test_g59_inputs import _Characters
from test_g531 import _parse
from test_g535_receipts import simulate_moe
from test_g536 import receipt
from test_g536_config import GRAPH

FLAGS = (*GRAPH, "--low-memory", "--g538-sweep")
LENGTHS = (2048, 3072, 4096, 6144, 8192)


@contextmanager
def _offline():
    tk = _Characters()
    tk.no_padding()
    tk.no_truncation()
    with (
        patch.object(sys, "path", sys.path[:]),
        patch("launch_g1.shutil.which", return_value="vllm"),
        patch.object(g59_inputs, "_tokenizer", return_value=tk),
        patch.object(g59_inputs, "score", return_value=True),
        # The inherited G3 client fixture models half of the dense model's KV in MiB.
        patch.dict(KV_MIB, {8192: 448}),
    ):
        yield


def simulate(root, spec, job):
    """Replace the G5.35 fixed 4096-token traffic with per-rank BF16 byte counts."""
    simulate_moe(root, spec, job)
    folder = trial_dir(root, job)
    suffix = job["suffix"]
    if job["mode"] == "C":
        route = resolve(topology(spec), job, suffix)
        # Each rank contributes one quarter of the new K/V, plus the owner's
        # int64 IDs or the last helper's single 2048-element BF16 hidden row.
        kv = (suffix // 4) * 48 * 2 * 4 * 128 * 2
        for rank, device in enumerate(route.order):
            path = folder / (f"helper-{device}.json" if rank else "worker.json")
            row = _load(path)
            row.update(
                tx_bytes=kv + (8 * suffix if rank == 0 else 4096 if rank == 3 else 0),
                rx_bytes=3 * kv + (8 * suffix if rank else 0) + (4096 if rank != 3 else 0),
            )
            if rank == 0:
                audit = job["prefix_audit"]
                row["g512"].update(reference_storage="cpu" if audit else "none", retained_tensors=96 if audit else 0)
            save(path, row)
    graph = receipt(job, True, four_streams_only(spec))
    if spec.get("owner_loads"):
        graph["captured"] = [k for n in spec["owner_loads"] for k in (n, n + 1)]
        if max(spec["owner_loads"]) >= 24 or (spec.get("g540_load") and 8192 in spec["lengths"]):
            graph.update(
                max_num_seqs=max(24, max(spec["owner_loads"]) + 1),
                budget=spec["budget"],
                npu_memory=dict(free_bytes=780 << 20, total_bytes=64 << 30, peak_allocated_bytes=62 << 30),
            )
    graph["mixed_tokens"] = job["background"] + suffix
    save(folder / "g536.json", graph)


def replay(root, *flags):
    """Run the full synthetic pipeline by default. Pass --smoke for the shorter fixture."""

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
        )
        if max(args.lengths) == 8192:
            args.g535_checkpoint["checked_max_len"] = 16640
        if g536_run.compare(args, deploy) != 1:
            raise AssertionError("Expected G5.38 diagnostic REVIEW")
        return _load(root / "summary.json")


class TestG538(unittest.TestCase):
    def test_model_context_for_reuse(self):
        from test_g535 import CONFIG

        spec = dict(CONFIG, max_position_embeddings=16384)
        g535_model.check_config(spec)
        with self.assertRaisesRegex(ValueError, "16640"):
            g535_model.check_config(spec, max_len=16640)
        g535_model.check_config(dict(spec, max_position_embeddings=16640), max_len=16640)

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name) / "run"
        path = patch.object(sys, "path", sys.path[:])
        path.start()
        self.addCleanup(path.stop)

    def test_matrix(self):
        args = _parse(self.root, *FLAGS)
        jobs = trials(vars(args))
        self.assertEqual(tuple(args.lengths), LENGTHS)
        self.assertEqual((len(jobs), jobs[0]["suffix"], args.budget), (661, 8192, 8320))
        self.assertEqual((args.g536_memory["owner_blocks"], args.g536_memory["helper_blocks"]), (184, 132))
        timed = [t for t in jobs if not t["warmup"] and not t["prefix_audit"]]
        self.assertEqual(len(timed), 480)
        counts = Counter((t["owner"], t["seed"], t["background"], t["suffix"]) for t in timed)
        self.assertEqual(
            set(counts),
            {(d, s, n, k) for d in (4, 7) for s in range(39987, 39993) for n in (4, 16) for k in LENGTHS},
        )
        self.assertEqual(set(counts.values()), {4})
        for name, (cmd, _, _) in launch_g5.services(args).items():
            if name in ("prefiller", "d4", "d5", "d6", "d7"):
                expected = 8192 if name == "prefiller" else 8320
                self.assertEqual(int(cmd[cmd.index("--max-num-batched-tokens") + 1]), expected)
                self.assertGreaterEqual(int(cmd[cmd.index("--max-model-len") + 1]), 8192 + 8192 + 128 + 32)
                self.assertNotIn("--long-prefill-token-threshold", cmd)

    def test_single_initiator_plans_and_services(self):
        for flag, lengths, loads, blocks in (
            ("--four-streams", LENGTHS, (4,), 148),
            ("--single-owner", (6144,), (4, 16), 168),
        ):
            with self.subTest(flag=flag):
                selection = [] if lengths == LENGTHS else ["--lengths", "6144"]
                args = _parse(self.root, *FLAGS, flag, *selection, "--devices", "6,7,10,11", "--p-device", "14")
                jobs = trials(vars(args))
                cells = len(loads) * len(lengths)
                self.assertEqual((len(jobs), jobs[-1]["slot"]), (33 * cells + 1, "drain"))
                self.assertEqual({t["owner"] for t in jobs}, {11})
                self.assertEqual(sum(t["warmup"] for t in jobs), 3 * cells)
                self.assertEqual(sum(t["slot"] == "audit" and not t["warmup"] for t in jobs), 6 * cells)
                timed = [t for t in jobs if not t["warmup"] and not t["prefix_audit"]]
                self.assertEqual(
                    Counter((t["suffix"], t["background"], t["seed"]) for t in timed),
                    {(n, b, s): 4 for n in lengths for b in loads for s in range(39987, 39993)},
                )
                self.assertEqual(args.g536_memory["owners"], [11])
                services = launch_g5.services(args)
                for d in args.devices:
                    cmd = services[f"d{d}"][0]
                    kv_bytes = int(cmd[cmd.index("--kv-cache-memory-bytes") + 1])
                    self.assertEqual(kv_bytes, (blocks if d == 11 else 132) * (12 << 20))
                    self.assertEqual("--enforce-eager" in cmd, d != 11)
                    self.assertEqual("--compilation-config" in cmd, d == 11)
                    if d == 11:
                        config = json.loads(cmd[cmd.index("--compilation-config") + 1])
                        self.assertEqual(
                            config["decode_cudagraph_capture_request_sizes"], [m for n in loads for m in (n, n + 1)]
                        )

    def test_single_initiator_replay(self):
        for flag, lengths, loads in (("--four-streams", "2048,8192", {"4"}), ("--single-owner", "6144", {"4", "16"})):
            with self.subTest(flag=flag), redirect_stdout(io.StringIO()):
                root = self.root.parent / flag[2:]
                report = replay(root, flag, "--lengths", lengths)
                self.assertEqual((report["status"], report["trials"]), ("G538_REVIEW", 67))
                self.assertFalse(report["smoke"])
                self.assertIs(report["g538_four_streams"], flag == "--four-streams")
                self.assertIs(report["g538_single_owner"], flag == "--single-owner")
                self.assertEqual(set(report["by_background"]), loads)
                for block in report["by_background"].values():
                    self.assertEqual(block["matched_seeds"], list(range(39987, 39993)))
                    self.assertEqual(set(block["by_length"]), set(lengths.split(",")))
                    for cell in block["by_length"].values():
                        self.assertEqual(set(cell["by_owner"]), {"7"})
                        self.assertEqual(cell["timing"]["bg_tpot_mean_ms"]["pairs"], 12)
                self.assertIn("TPOT", g538_stats.review(report))
                summary, pairs = review_g538.review(report)
                self.assertEqual(summary["counts"]["audit_tensors"], 12 * 96)
                self.assertEqual(len(pairs), 24)
                for pair in pairs:
                    self.assertAlmostEqual(
                        pair["span_saved_after_warm_ms"],
                        (pair["native_tpot_ms"] - pair["pcp_tpot_ms"]) * 127 - pair["extra_warm_ms"],
                    )
                with self.assertRaises(ValueError):
                    g538_stats.review(dict(report, g538_four_streams=False, g538_single_owner=False))
                folder = root / "graph"
                spec = _load(folder / "plan.json")
                path = trial_dir(folder, trials(spec)[1]) / "g536.json"
                save(path, dict(_load(path), captured=[4, 5, 16, 17] if len(loads) == 1 else [4, 5]))
                with _offline(), self.assertRaises(ValueError):
                    g538_verify.verify(root)

    def test_length_selection(self):
        for lengths in ((2048, 4096), (8192,)):
            args = _parse(self.root, *FLAGS, "--lengths", ",".join(map(str, lengths)))
            jobs = trials(vars(args))
            self.assertEqual({t["suffix"] for t in jobs}, set(lengths))
            self.assertEqual(len(jobs), len(lengths) * 132 + 1)
            self.assertEqual(args.budget, 8320 if 8192 in lengths else 8192)
        for options in (
            ("--lengths", "2048,2048"),
            ("--lengths", "4096,2048"),
            ("--lengths", "1024"),
            ("--rules", "2048:2,3072:4,4096:4,6144:4,8192:4"),
            ("--g537-frequency",),
            ("--smoke", "--four-streams"),
            ("--smoke", "--single-owner"),
            ("--single-owner", "--four-streams"),
            ("--g539-chunked", "--single-owner"),
            ("--graph-first",),
            ("--bg-output", "256"),
            ("--pad-projections",),
        ):
            with self.subTest(options=options), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                _parse(self.root, *FLAGS, *options)
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            _parse(self.root, *GRAPH, "--g538-sweep")
        for flag in ("--four-streams", "--single-owner"):
            with self.subTest(flag=flag), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                _parse(self.root, *GRAPH, "--low-memory", flag)

    def test_matched_prompts(self):
        with _offline():
            spec = vars(_parse(self.root, *FLAGS))
            reference = vars(_parse(self.root, *GRAPH, "--low-memory"))
            for seed in range(39987, 39993):
                standard = g59_inputs.for_run(reference, seed, 4096)
                for length in LENGTHS:
                    task = g59_inputs.for_run(spec, seed, length)
                    self.assertEqual(len(task["append"]) + 1, length)
                    for key in ("prime", "answers", "shards"):
                        self.assertEqual(task[key], standard[key])
                    if length == 4096:
                        self.assertEqual(task, standard)

    def _reject(self, path, altered):
        original = path.read_bytes()
        save(path, altered)
        try:
            with self.assertRaises(ValueError):
                g538_verify.verify(self.root)
        finally:
            path.write_bytes(original)

    def test_replay(self):
        with redirect_stdout(io.StringIO()):
            report = replay(self.root, "--smoke")
        self.assertEqual((report["status"], report["trials"]), ("G538_SMOKE_REVIEW", 41))
        self.assertEqual(report["memory"]["owner_blocks"], 148)
        self.assertEqual((report["warmup_trials"], report["timing_trials"], report["audit_trials"]), (15, 20, 5))
        self.assertEqual(review_g538.review(report)[0]["matched_pairs"], 10)
        with (
            patch.dict(report["cases"][0]["arms"]["audit"]["readback"], checked_tensors=0),
            self.assertRaisesRegex(ValueError, "independent audit"),
        ):
            review_g538.review(report)
        block = report["by_background"]["4"]
        self.assertEqual(block["matched_seeds"], [39987])
        self.assertEqual(set(block["by_length"]), set(map(str, LENGTHS)))
        for cell in block["by_length"].values():
            tpot = cell["timing"]["bg_tpot_mean_ms"]
            self.assertEqual((tpot["n"], tpot["pairs"]), (1, 2))
            self.assertAlmostEqual(tpot["delta_ms"]["mean"], tpot["mean_ms"]["pcp"] - tpot["mean_ms"]["native"])
        self.assertFalse((self.root / "eager").exists())
        folder = self.root / "graph"
        spec = _load(folder / "plan.json")
        self.assertEqual(spec["deployment_order"], ["graph"])
        self.assertEqual(
            lzma.decompress(next(self.root.glob("pcp-live-g538_smoke-*.xz")).read_bytes()),
            (self.root / "summary.json").read_bytes(),
        )
        with _offline():
            self.assertEqual(g538_verify.verify(self.root), report)
            self._reject(
                folder / "plan.json", dict(spec, g535_checkpoint=dict(spec["g535_checkpoint"], checked_max_len=16384))
            )
            path = folder / "commands.json"
            for service, option, value in (
                ("prefiller", "--max-model-len", 16384),
                ("d7", "--max-model-len", 16384),
                ("d7", "--max-num-batched-tokens", 8192),
                ("d7", "--kv-cache-memory-bytes", 132 * (12 << 20)),
                ("d6", "--kv-cache-memory-bytes", 148 * (12 << 20)),
            ):
                with self.subTest(service=service, option=option):
                    commands = _load(path)
                    command = commands[service][0]
                    command[command.index(option) + 1] = str(value)
                    self._reject(path, commands)
            jobs = trials(spec)
            trial = next(t for t in jobs if t["suffix"] == 8192 and t["slot"] == "audit" and not t["warmup"])
            target = trial_dir(folder, trial)
            for file, change in (
                ("worker.json", dict(reuse_hit=12288)),
                ("worker.json", dict(tx_bytes=(96 << 20) + 32768)),
                ("g536.json", dict(mixed_tokens=4100)),
                ("g536.json", dict(captured=[4])),
                # A perfect replay ratio alone does not prove the 32-token output was covered.
                ("g536.json", dict(after={"5": dict(steps=30, replays=30)})),
            ):
                with self.subTest(file=file, change=change):
                    path = target / file
                    self._reject(path, dict(_load(path), **change))

    def test_shorter_replay(self):
        with redirect_stdout(io.StringIO()):
            report = replay(self.root, "--smoke", "--lengths", "2048,4096")
        self.assertEqual(report["trials"], 17)
        self.assertEqual(set(report["by_background"]["4"]["by_length"]), {"2048", "4096"})
        self.assertEqual(report["memory"]["owner_blocks"], 132)
        plan = _load(self.root / "graph" / "plan.json")
        self.assertNotIn("checked_max_len", plan["g535_checkpoint"])
        self.assertEqual((plan["budget"], plan["g538_max_len"]), (8192, 16384))
