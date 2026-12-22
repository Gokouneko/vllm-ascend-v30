# SPDX-License-Identifier: Apache-2.0
"""Exercise the resident G4J helper against an independent full-attention CPU oracle."""

import hashlib
import json
from contextlib import nullcontext
from queue import Queue
from types import SimpleNamespace as NS
from unittest.mock import patch

import g4c_plan
import g4f_plan
import g4j_plan
import g22_helper
import test_g22_worker as fixture
import torch
from g1_split import Layout, gather
from g1_verify import digest
from g2_transport import wire
from g3_plan import suite_wire
from g22_plan import trial_dir
from test_g1_split import Wire
from test_g2_layout import CFG
from test_g2_worker import WorkerFixture


class TestG4JHelper(WorkerFixture):
    def setUp(self):
        super().setUp()
        queues = [Queue(), Queue()]
        self.d, self.h = (Wire(rank, queues) for rank in (0, 1))
        self.stack.enter_context(patch.object(g22_helper, "link", return_value=nullcontext(self.h)))
        rows = {(8, 2): ((8, 10, 8), (6, 8, 10)), (4, 2): ((4, 6, 6), (2, 6, 6))}
        self.stack.enter_context(patch.object(g4c_plan, "ROWS", rows))
        fixture.TestG22Worker._attach_projections(self.model, fixture.IdentityMLP)
        self.worker.vllm_config = NS()
        self.sequence = []
        self.stack.enter_context(patch.object(g22_helper, "suite_trials", return_value=self.sequence))
        self.mod.save(self.folder / "g22.json", dict(g3=True, g4j=True))
        self.mod.save(self.folder / "release.json", dict(request="prime", reuse_request="reuse"))
        checksum = hashlib.sha256()
        for layer in self.layers:
            prefix = gather(layer.kv_cache, self.layout.pages[: CFG.prefix // CFG.block])
            self.d(0, CFG.shape(CFG.prefix), prefix)
            checksum.update(prefix.view(torch.int16).numpy())
        self.signature = checksum.hexdigest()
        self.expected = []

    def _enqueue(self, chunks):
        plan = g4j_plan.plan(NS(model="tiny", link_port=29587), chunks)
        trial = dict(g4j_plan.trials(plan)[0], index=len(self.sequence), suffix=8, background=2)
        self.sequence.append(trial)
        self.ids[2:] += 1
        prompt = [7] * CFG.prefix + self.ids[2:].tolist()
        pools = [layer.kv_cache.clone() for layer in self.layers]
        hidden = self.oracle(pools)
        kv = [gather(pool, self.layout.pages) for pool in pools]
        for j in range(chunks):
            cfg = g4j_plan.layout(CFG, trial, j)
            size = 2 * cfg.half
            ids = torch.tensor(prompt[cfg.middle : cfg.end])
            entry = dict(
                trial_index=trial["index"],
                chunk_index=j,
                chunks=chunks,
                chunk_prefix=cfg.prefix,
                chunk_size=size,
                cell=trial["cell"],
                suffix=size,
                mode="C",
                request=f"append-{trial['index']}",
                peers=["a", "b"] if not j else ["b", "a"],
                scheduled=size + 2,
                prefix_sha256=self.signature,
                prompt_sha256=digest(prompt),
                suffix_ids_sha256=digest(ids.tolist()),
                g4f=True,
                g4f_arm="E",
                append_arm="E",
                phase="warmup",
                accuracy_only=False,
                g4_candidate="OM",
                row_plan=g4f_plan.geometry("D", 2, size, "E"),
            )
            folder = g4j_plan.chunk_dir(self.folder, trial, j)
            folder.mkdir(parents=True)
            self.mod.save(folder / "entry.json", entry)
            self.d(0, (cfg.half,), ids)
            for full in kv:
                self.d(0, cfg.shape(cfg.half), full[:, cfg.prefix : cfg.middle])
            tail = cfg.end - CFG.prefix + 2
            self.expected.append(
                (folder, entry, [full[:, cfg.middle : cfg.end] for full in kv], hidden[tail - 1 : tail])
            )
        return trial

    def _serve(self):
        request = dict(request="prime", g3_trials=len(self.sequence))
        return g22_helper.run_helper(self.worker, request, 29587, lambda _: dict(model="tiny", visible="10"))

    def _check(self, chunks):
        first = self._enqueue(chunks)
        self.sequence.append(dict(index=1, mode="B1"))
        last = self._enqueue(chunks)
        result = self._serve()
        half = CFG.half // chunks
        self.assertEqual(result["calls"], len(suite_wire(CFG, self.sequence)))
        warm = json.loads((self.folder / "warm_helper.json").read_text())
        self.assertEqual(warm["rehearsal_counts"], [half] * CFG.layers)
        self.assertEqual(self.d(1, (1,)).item(), 1)
        for folder, entry, kv, hidden in self.expected:
            for expected in kv:
                self.assertTrue(torch.equal(self.d(1, CFG.shape(half)), expected))
            self.assertTrue(torch.equal(self.d(1, (1, CFG.hidden)), hidden))
            receipt = json.loads((folder / "helper.json").read_text())
            for field in ("chunk_prefix", "chunk_size", "chunk_index", "chunks", "prefix_sha256", "prompt_sha256"):
                self.assertEqual(receipt[field], entry[field])
            self.assertEqual(receipt["token_sha256"], entry["suffix_ids_sha256"])
            self.assertEqual(receipt["projection_probe"]["mlp_probe"]["selected"], g4f_plan.selected("H", 2, 2 * half))
            self.assertEqual(receipt["counts"], [half] * CFG.layers)
            self.assertEqual(receipt["calls"], 2 * CFG.layers + 2)
        for t in (first, last):
            receipt = json.loads((trial_dir(self.folder, t) / "helper.json").read_text())
            self.assertEqual(receipt, dict(trial_index=t["index"], chunks=chunks, request=f"append-{t['index']}"))

    def test_two_chunks_reuse_both_halves_within_one_request(self):
        self._check(2)

    def test_single_chunk(self):
        self._check(1)

    def test_wrong_second_chunk_rejected_before_next_transfer(self):
        trial = self._enqueue(2)
        folder, entry, *_ = self.expected[-1]
        self.mod.save(folder / "entry.json", dict(entry, peers=["a", "c"]))
        with self.assertRaisesRegex(ValueError, "changed request, prompt or peers"):
            self._serve()
        self.assertEqual(self.h.calls, CFG.layers + 1 + 2 * CFG.layers + 2)
        self.assertFalse((trial_dir(self.folder, trial) / "helper.json").exists())

    def test_reject_full_append_geometry_for_first_chunk(self):
        self._enqueue(2)
        folder, entry, *_ = self.expected[0]
        self.mod.save(folder / "entry.json", dict(entry, row_plan=g4f_plan.geometry("D", 2, 8, "E")))
        with self.assertRaisesRegex(ValueError, "Inconsistent G4F timing"):
            self._serve()
        self.assertEqual(self.h.calls, CFG.layers + 1)

    def test_reject_stale_request_between_trials(self):
        self._enqueue(2)
        second = self._enqueue(2)
        folder, entry, *_ = self.expected[2]
        self.mod.save(folder / "entry.json", dict(entry, request="append-0"))
        with self.assertRaisesRegex(ValueError, "Repeated G4J request"):
            self._serve()
        self.assertEqual(self.h.calls, CFG.layers + 1 + (2 * CFG.layers + 2) * 2)
        self.assertFalse((trial_dir(self.folder, second) / "helper.json").exists())

    def test_deployment_wire(self):
        cfg = Layout()
        warm = wire(cfg)[: cfg.layers + 1]
        for chunks in (1, 2):
            plan = g4j_plan.plan(NS(model="tiny", link_port=29587), chunks)
            trials = g4j_plan.trials(plan)
            hot = wire(g4j_plan.layout(cfg, trials[0], 0))[cfg.layers + 1 :]
            self.assertEqual(len(hot), 58)
            self.assertEqual(hot[0], (0, (2048 // chunks,), "int64"))
            self.assertEqual(suite_wire(cfg, trials), warm + hot * (chunks * sum(t["mode"] == "C" for t in trials)))
