# SPDX-License-Identifier: Apache-2.0
"""Exercise the plan, four-device receipts, in-run and offline verification without an NPU."""

import io
import lzma
import sys
import tempfile
import unittest
from collections import Counter
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

import g59_inputs
import g535_model
import g536_run
import g537_verify
import launch_g5
import review_g537
from g1_verify import digest
from g5_plan import resolve, save, topology, trial_dir, trials
from g537_plan import milestones
from test_g5_verify import _load
from test_g59_inputs import _Characters
from test_g531 import _parse
from test_g535_receipts import simulate_moe
from test_g536 import receipt
from test_g536_config import GRAPH
from test_g537_audit import simulate_client

FLAGS = (*GRAPH, "--low-memory", "--g537-frequency")


def simulate(root, spec, job):
    simulate_moe(root, dict(spec, bg_output=128), job)
    folder = trial_dir(root, job)
    route = resolve(topology(spec), job, 4096)
    k = job["injections"]
    prime, bg, appends, reuse = simulate_client(folder, spec, job)
    shadow, tail = _load(folder / "shadow.json")
    decisions = []
    for name in ("warm", *(["open"] if route.width > 1 else []), *(f"warm-{d}" for d in route.order[1:])):
        path = folder / f"{name}.json"
        save(path, dict(_load(path), request=prime["request_id"]))
    for i, (append, position) in enumerate(zip(appends, milestones(k))):
        event = folder / f"event-{i:02d}"
        decisions.append(dict(shadow, request_id=append["request_id"], step=position + 40))
        worker = _load(folder / "worker.json")
        hashes = [digest(append["prompt_ids"][j : j + route.shard]) for j in range(8192, 12288, route.shard)]
        worker.update(
            request=append["request_id"],
            prompt_sha256=append["prompt_sha256"],
            shard_hashes=hashes,
            peers=[r["request_id"] for r in bg],
            decode_lengths=[128 + position] * len(bg),
            decode_ids=[r["output_ids"][position - 1] for r in bg],
            top1=[r["output_ids"][position] for r in bg] + [append["output_ids"][0]],
        )
        if i + 1 < k:
            for key in ("reuse_request", "reuse_hit", "g510"):
                worker.pop(key, None)
        else:
            worker["reuse_request"] = reuse["request_id"]
        if route.width > 1:
            audit = job["prefix_audit"]
            worker["g512"].update(reference_storage="cpu" if audit else "none", retained_tensors=96 if audit else 0)
        save(event / "entry.json", worker)
        save(event / "worker.json", worker)
        for rank, d in enumerate(route.order[1:], 1):
            helper = _load(folder / f"helper-{d}.json")
            save(event / f"helper-{d}.json", dict(helper, request=worker["request"], shard_sha256=hashes[rank]))
    save(folder / "shadow.json", decisions + [dict(tail, request_id=reuse["request_id"], step=400)])
    graph = receipt(job, True, spec.get("g535_smoke", False))
    graph["after"][str(job["background"] + 1)] = dict(steps=k * 19, replays=k * 19)
    save(event / "g536.json", graph)


class TestFrequency(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name) / "run"
        p = patch.object(sys, "path", sys.path[:])
        p.start()
        self.addCleanup(p.stop)

    def test_matrix(self):
        args = _parse(self.root, *FLAGS)
        jobs = trials(vars(args))
        self.assertEqual((len(jobs), sum(t["injections"] for t in jobs)), (413, 1513))
        timed = [t for t in jobs if not t["warmup"] and t["slot"] not in ("audit", "drain")]
        cells = Counter((t["owner"], t["background"], t["seed"], t["injections"]) for t in timed)
        self.assertEqual((len(cells), set(cells.values())), (96, {4}))
        seeds = {t["seed"] for t in timed}
        self.assertEqual({s % 4 for s in seeds}, set(range(4)))
        self.assertEqual(len({s + i for s in seeds for i in range(8)}), 48)
        self.assertEqual({t["injections"] for t in jobs}, {1, 2, 4, 8})
        self.assertEqual(args.g536_memory["owner_blocks"], 152)
        self.assertEqual(milestones(8), tuple(range(32, 215, 26)))
        for flags in ((*GRAPH, "--g537-frequency"), (*FLAGS, "--graph-first"), (*FLAGS, "--bg-output", "128")):
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                _parse(self.root, *flags)

    def test_replay(self):
        args = _parse(self.root, *FLAGS, "--smoke")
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
        tk = _Characters()
        tk.no_padding()
        tk.no_truncation()

        def deploy(a):
            a.out.mkdir()
            save(a.out / "plan.json", vars(a))
            save(a.out / "commands.json", launch_g5.services(a))
            spec = _load(a.out / "plan.json")
            for job in trials(spec):
                simulate(a.out, spec, job)
                g537_verify.verify_trial(a.out, spec, job)
            return 0

        with (
            patch.object(g59_inputs, "_tokenizer", return_value=tk),
            redirect_stdout(io.StringIO()),
            patch("launch_g1.shutil.which", return_value="vllm"),
        ):
            self.assertEqual(g536_run.compare(args, deploy), 1)
            summary = _load(self.root / "summary.json")
            self.assertEqual(
                (summary["status"], summary["trials"], summary["total_appends"]), ("G537_SMOKE_REVIEW", 14, 49)
            )
            self.assertEqual(summary, g537_verify.verify(self.root))
            result, pairs = review_g537.review(summary)
            self.assertEqual(result["counts"]["pairs"], 4)
            self.assertEqual(result["counts"]["audited_appends"], 9)
            for pair in pairs:
                self.assertAlmostEqual(
                    pair["span_saved_after_warm_ms"],
                    (pair["native_tpot_ms"] - pair["pcp_tpot_ms"]) * 255 - pair["extra_warm_ms"],
                )
            summary["background_output"] = 128
            with self.assertRaisesRegex(ValueError, "observation window"):
                review_g537.review(summary)
            summary["background_output"] = 256
            self.assertEqual(set(summary["comparison"]["by_background"]["4"]), {"1", "8"})
            self.assertEqual(
                lzma.decompress(next(self.root.glob("*.xz")).read_bytes()), (self.root / "summary.json").read_bytes()
            )
            folder = self.root / "graph"
            spec = _load(folder / "plan.json")
            job = next(t for t in trials(spec) if t["slot"] == "audit" and t["injections"] == 8)
            path = trial_dir(folder, job) / "event-03" / "worker.json"
            worker = _load(path)
            worker["g512"]["checked_tensors"] = 94
            save(path, worker)
            with self.assertRaisesRegex(ValueError, "readback"):
                g537_verify.verify_trial(folder, spec, job)
            worker["g512"]["checked_tensors"] = 96
            save(path, worker)
            path = trial_dir(folder, job) / "event-07" / "g536.json"
            graph = _load(path)
            graph["after"]["5"] = dict(steps=19, replays=19)
            save(path, graph)
            with self.assertRaisesRegex(ValueError, "replay count"):
                g537_verify.verify_trial(folder, spec, job)
