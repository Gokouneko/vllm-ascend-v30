# SPDX-License-Identifier: Apache-2.0
"""Exercise collection, head-tail restoration and repeat controls on CPU."""

from __future__ import annotations

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS

import torch
from launch_native import request, write
from native_plan import partition, settings
from native_verify import Shape, evaluate, read
from native_worker import Capture
from test_native_worker import CFG, Model, N, metadata


class Engine:
    def __init__(self, drift):
        self.drift = drift

    def collective_rpc(self, name, args=(), timeout=None):
        if name == "native_end":
            return [capture.finish() for capture in self.captures]
        folder, self.pcp, length = args
        self.captures = []
        for rank in range(self.pcp):
            model = Model()
            capture = Capture(Path(folder) / f"rank{rank}", model, self.pcp, rank, length, CFG)
            capture.record.update(lm_head="head", model="model", runner="cpu")
            md, ctx = metadata(self.pcp)
            md.slot_mapping = md.slot_mapping.view(self.pcp, -1).flip(1).flatten()
            capture.install(lambda md=md, ctx=ctx: (dict.fromkeys(("0", "1"), md), ctx))
            self.captures.append(capture)
        return list(range(self.pcp))

    def generate(self, prompts, sampler, use_tqdm):
        ids = prompts[0]["prompt_token_ids"]
        for capture in self.captures:
            # Present rows in reverse order to test scatter by actual positions.
            pos = torch.tensor(partition(N, self.pcp, capture.rank)[::-1])
            if self.drift:
                capture.model.model.layers[1].self_attn.attn.kv_cache[1, 2, -1] += 1
            rows = capture.model(torch.tensor(ids)[pos], pos)
            if capture.rank == 0:
                last = rows[pos == N - 1]
            logits = capture.model.compute_logits(last)
        return [NS(finished=True, prompt_token_ids=ids, outputs=[NS(token_ids=[int(logits.argmax())])])]


class VerifyTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.out = Path(tmp.name)
        write(self.out / "plan.json", dict(model="model", devices=[8, 9], vocab_size=2))

    def run_fixture(self, drift=()):
        for pcp in (1, 2):
            root = self.out / f"pcp{pcp}"
            root.mkdir()
            write(
                root / "engine.json",
                dict(config=settings("model", pcp), devices="8" if pcp == 1 else "8,9", versions={}),
            )
            for repeat in range(2):
                request(Engine(pcp == 2 and repeat in drift), None, root / f"{N}-{repeat}", pcp, N)

    def report(self):
        report = evaluate(self.out, shape=Shape(hidden=2, heads=1, dim=1, layers=2), lengths=[N])
        json.dumps(report, allow_nan=False)
        return report

    def test_matching_native_path_and_bad_evidence(self):
        self.run_fixture()
        self.assertEqual(self.report()["status"], "NATIVE_MATCH")
        path = self.out / "pcp2" / f"{N}-1" / "rank1" / "rank.json"
        record = read(path)
        record["sha256"]["kv_1"] = "0" * 64
        write(path, record)
        self.assertEqual(self.report()["status"], "NATIVE_REVIEW")
        record["token_ids"][0] += 1
        write(path, record)
        with self.assertRaisesRegex(ValueError, "Invalid native prefill"):
            self.report()

    def test_stable_cross_mode_kv_drift_and_corrupt_logits(self):
        self.run_fixture(drift=[0, 1])
        report = self.report()
        self.assertEqual(report["status"], "NATIVE_DIFF")
        cross = report["cases"][0]["comparisons"]["pcp1_vs_2_a"]
        self.assertEqual(cross["first_observed_diff"], "layer_1_v")
        self.assertEqual(cross["tensors"]["layer_1_v"]["first_at"], [N - 1, 0, 0])
        self.assertTrue(cross["token_match"])
        path = self.out / "pcp2" / f"{N}-1" / "rank0" / "logits.bin"
        path.write_bytes(b"x" * path.stat().st_size)
        with self.assertRaisesRegex(ValueError, "digest"):
            self.report()

    def test_unstable_pcp2_control(self):
        self.run_fixture(drift=[1])
        report = self.report()
        self.assertEqual(report["status"], "NATIVE_REVIEW")
        self.assertEqual(report["cases"][0]["issues"], ["pcp2_repeat"])
