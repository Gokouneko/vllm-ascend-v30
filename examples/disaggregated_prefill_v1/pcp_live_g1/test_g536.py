# SPDX-License-Identifier: Apache-2.0
"""Replay paired G5.36 deployments and verify their archives on the CPU."""

import io
import lzma
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import g5_verify
import g59_inputs
import g518_results
import g535_model
import g536_run
import g536_verify
import launch_g5
from g5_plan import save, trial_dir, trials
from test_g5_verify import _load
from test_g59_inputs import _Characters
from test_g531 import _parse
from test_g535_receipts import simulate_moe
from test_g536_config import GRAPH


def receipt(trial, graph, smoke):
    load = trial["background"]
    return dict(
        index=trial["index"],
        owner=trial["owner"],
        background=load,
        mode="graph" if graph else "eager",
        effective_mode="FULL_DECODE_ONLY" if graph else "NONE",
        captured=([4, 5] if smoke else [4, 5, 16, 17]) if graph else [],
        before={str(load): dict(steps=31, replays=31 if graph else 0)},
        after={
            str(load + 1): dict(steps=31, replays=31 if graph else 0),
            str(load): dict(steps=60, replays=60 if graph else 0),
        },
        prime_tokens=1,
        mixed_tokens=4096 + load,
        reuse_tokens=128,
    )


class TestG536(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name) / "run"
        paths = patch.object(sys, "path", sys.path[:])
        paths.start()
        self.addCleanup(paths.stop)

    def test_dry_run_order_and_failure(self):
        a = _parse(self.root, *GRAPH, "--smoke", "--graph-first")
        seen = []

        def deploy(config):
            seen.append(config.g536_mode)
            if not config.dry_run:
                raise RuntimeError("No memory to capture graph")
            return 0

        with redirect_stdout(io.StringIO()), patch("launch_g1.shutil.which", return_value="vllm"):
            self.assertEqual(g536_run.compare(a, deploy), 0)
            self.assertFalse(self.root.exists())
            self.assertEqual(seen, ["graph", "eager"])
            a.dry_run = False
            with self.assertRaisesRegex(RuntimeError, "No memory"):
                g536_run.compare(a, deploy)
        self.assertEqual(seen, ["graph", "eager", "graph"])
        failure = _load(self.root / "summary.json")
        self.assertEqual((failure["stage"], failure["status"]), ("graph", "G536_SMOKE_FAIL"))

    def test_bad_replays(self):
        trial = dict(owner=7, background=4, suffix=4096, index=8)
        spec = dict(g536_mode="graph", g535_smoke=True)
        for bad in (
            dict(prime_tokens=4),
            dict(mixed_tokens=1028),
            dict(captured=[4]),
            dict(owner=4),
            dict(effective_mode="NONE"),
            dict(after={}),
            dict(before={"4": dict(steps=31, replays=30)}),
            dict(before={"4": dict(steps=0, replays=0)}),
        ):
            save(self.root.parent / "g536.json", dict(receipt(trial, True, True), **bad))
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                g536_verify.check_receipt(self.root.parent, spec, trial)
        row = receipt(trial, False, True)
        row["before"]["4"]["replays"] = 1
        save(self.root.parent / "g536.json", row)
        with self.assertRaisesRegex(ValueError, "unexpected"):
            g536_verify.check_receipt(self.root.parent, dict(spec, g536_mode="eager"), trial)

    def replay(self, smoke):
        args = _parse(self.root, *GRAPH, *(["--smoke", "--graph-first"] if smoke else []))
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

        def deploy(a):
            a.out.mkdir()
            save(a.out / "plan.json", vars(a))
            save(a.out / "commands.json", launch_g5.services(a))
            spec = _load(a.out / "plan.json")
            for job in trials(spec):
                simulate_moe(a.out, spec, job)
                row = receipt(job, a.g536_mode == "graph", smoke)
                save(trial_dir(a.out, job) / "g536.json", row)
            return 0

        tokenizer = _Characters.from_file("/local/qwen/tokenizer.json")
        tokenizer.no_padding()
        tokenizer.no_truncation()
        with (
            redirect_stdout(io.StringIO()),
            patch("launch_g1.shutil.which", return_value="vllm"),
            patch.object(g59_inputs, "_tokenizer", return_value=tokenizer),
            patch.object(g59_inputs, "score", return_value=True),
        ):
            self.assertEqual(g536_run.compare(args, deploy), 1)
        report = _load(self.root / "summary.json")
        label = "G536_SMOKE" if smoke else "G536"
        self.assertEqual(report["status"], label + "_REVIEW")
        self.assertEqual(report["trials"], 24 if smoke else 370)
        for load, block in report["comparison"]["by_background"].items():
            tpot = block["timing"]["bg_tpot_mean_ms"]
            for contrast in ("C-A", "D-B"):
                self.assertEqual(block["paired_scores"][contrast]["append"]["n"], 2 if smoke else 24)
            self.assertEqual(tpot["n"], 1 if smoke else 6)
            # Simulated clients use real timestamps. Each inner G5.35 deployment
            # labels PCP as C and native as A, independent of the outer labels.
            inner = [
                report["deployments"][mode]["by_background"][load]["timing"]["bg_tpot_mean_ms"]
                for mode in ("eager", "graph")
            ]
            eager, graph = (row["delta_ms"]["C-A"]["mean"] for row in inner)
            self.assertAlmostEqual(tpot["delta_ms"]["(D-C)-(B-A)"]["mean"], graph - eager)
        for mode in ("graph", "eager"):
            with self.assertRaisesRegex(ValueError, "g536_verify"):
                g5_verify.verify(self.root / mode)
        *parts, manifest = g518_results.result_files(self.root, stage=label.lower())
        self.assertTrue(manifest.name.startswith("pcp-live-" + label.lower()))
        self.assertEqual(
            lzma.decompress(b"".join(p.read_bytes() for p in parts)), (self.root / "summary.json").read_bytes()
        )
        path = self.root / "graph" / "commands.json"
        commands = _load(path)
        commands["d4"][0].append("--enforce-eager")
        save(path, commands)
        with self.assertRaisesRegex(ValueError, "commands"):
            g536_verify.verify(self.root)

    def test_smoke(self):
        self.replay(True)

    def test_full(self):
        self.replay(False)
