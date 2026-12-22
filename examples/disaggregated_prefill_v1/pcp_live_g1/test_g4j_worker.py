# SPDX-License-Identifier: Apache-2.0
"""Exercise two real CPU D/H mixed forwards from a single scheduling admission."""

import importlib
import unittest
from contextlib import nullcontext
from copy import deepcopy
from types import SimpleNamespace as NS
from unittest.mock import patch

import g4c_plan
import g4j_plan
import test_g22_worker as fixture
import torch
from g1_verify import digest
from g22_plan import trial_dir
from test_g2_layout import CFG
from test_g2_worker import Runner


class TestG4JWorker(unittest.TestCase):
    def setUp(self):
        # Borrow the resident warmup, real CPU attention, helper and delayed-sampling fixture.
        case = self.case = fixture.TestG22Worker()
        self.addCleanup(case.doCleanups)
        case.setUp()
        self.mod = importlib.import_module("g4j_worker")
        case.worker = self.mod.G4JWorker()
        case.worker.model_runner = NS(get_model=lambda: case.model)
        case._instrument(fixture.IdentityMLP)
        case._attach_projections(case.helper.model_runner.get_model(), fixture.IdentityMLP)
        rows = {(8, 2): ((8, 10, 8), (6, 8, 10)), (4, 2): ((4, 6, 6), (2, 6, 6))}
        case.stack.enter_context(patch.object(g4c_plan, "ROWS", rows))

    def _run(self, chunks, *, corrupt=None):
        c = self.case
        plan = g4j_plan.plan(NS(model="tiny", link_port=c.plan["port"]), chunks)
        c.sequence = [dict(t, suffix=8, background=2) for t in g4j_plan.trials(plan)[:2]]
        c.mod.save(c.folder / "g22.json", plan)
        with (
            patch.object(g4j_plan, "trials", return_value=c.sequence),
            patch.object(c, "_trial", lambda t: self._trial(t, corrupt)),
        ):
            c._run()
        for t in c.sequence:
            folder = trial_dir(c.folder, t)
            marker = c.mod.read(folder, "worker")
            self.assertEqual(marker, dict(trial_index=t["index"], chunks=chunks, request=f"append-{t['index']}"))
            if t["mode"] == "C":
                self.assertEqual(c.mod.read(folder, "helper"), marker)
            else:
                self.assertFalse((folder / "helper.json").exists())

    def _trial(self, trial, corrupt):
        c = self.case
        index, chunks = trial["index"], trial["chunks"]
        rid = f"append-{index}"
        split = trial["mode"] == "C"
        folder = trial_dir(c.folder, trial)
        c._prime(index)
        armed = dict(c.armed, g4c_stream=trial["g4c_stream"], mode=trial["mode"], suffix=8)
        c.mod.save(folder / "armed.json", armed)
        peers = c.output.scheduled_cached_reqs.req_ids
        pools = [layer.kv_cache.clone() for layer in c.layers]
        for j in range(chunks):
            segment = g4j_plan.chunk_dir(c.folder, trial, j)
            segment.mkdir()
            cfg = g4j_plan.layout(CFG, trial, j)
            lo, hi = cfg.prefix - CFG.prefix + 2, cfg.end - CFG.prefix + 2
            size = hi - lo
            ids, positions, slots = c.full
            c.ids = torch.cat((ids[:2] + j, ids[lo:hi]))
            c.positions = torch.tensor([4 + j, 2 + j, *positions[lo:hi]])
            c.md.slot_mapping = torch.cat((torch.tensor([6 + j, 8 + j]), slots[lo:hi]))
            c.md.seq_lens_list = [5 + j, 3 + j, cfg.end]
            c.md.actual_seq_lengths_q = [1, 2, size + 2]
            c.md.num_actual_tokens = size + 2
            c.expected = c.oracle(pools)
            output = deepcopy(c.output)
            output.inputs = c.ids, c.positions
            output.total_num_scheduled_tokens = size + 2
            output.num_scheduled_tokens = {peers[0]: 1, rid: size, peers[1]: 1}
            if j == 0:
                output.scheduled_new_reqs[0].req_id = rid
            else:
                output.scheduled_new_reqs = []
                output.scheduled_cached_reqs = NS(req_ids=[peers[1], rid, peers[0]], num_computed_tokens=[5, 12, 3])
            with nullcontext() if split else patch.object(c.model, "forward", c._native):
                c.worker.execute_model(output)
            if not j:
                new = output.scheduled_new_reqs[0]
                self.assertEqual(new.prompt_token_ids, c.prompt)
                new.prompt_token_ids[-1] += 1  # The runner's copy is no longer authoritative.
            self.assertFalse(c.worker._g2_step.sampled)
            decodes_only = split and chunks == 2 and not j
            sample = patch.object(Runner, "sample_tokens", lambda runner: c.model.compute_logits(runner.hidden[:2]))
            with sample if decodes_only else nullcontext():
                logits = c.worker.sample_tokens()
            expected = c.expected[:2] if decodes_only else c.expected[[0, 1, -1]]
            self.assertTrue(torch.equal(logits, 2 * expected.float()))
            if split:
                for layer, pool in zip(c.layers, pools):
                    self.assertTrue(torch.equal(layer.kv_cache, pool))
            entry = c.mod.read(segment, "entry")
            self.assertEqual(entry["prompt_sha256"], digest(c.prompt))
            self.assertEqual(entry["suffix_ids_sha256"], digest(c.prompt[cfg.middle : cfg.end]))
            self.assertEqual(entry["scheduled"], size + 2)
            self.assertEqual(entry["chunk_prefix"], cfg.prefix)
            self.assertFalse((segment / "worker.json").exists())
            self.assertFalse((folder / "worker.json").exists())
        if corrupt is not None:
            c.layers[0].kv_cache[0, corrupt, 0, 0, 0] += 1
        reuse = NS(req_id=f"reuse-{index}", prompt_token_ids=c.prompt + [1, 2], num_computed_tokens=len(c.prompt))
        c.worker.execute_model(NS(num_scheduled_tokens={reuse.req_id: CFG.block}, scheduled_new_reqs=[reuse]))
        self.assertFalse(hasattr(c.worker, "_g4j_first"))
        self.assertFalse(hasattr(c.worker, "_g4j_prompt"))
        for j in range(chunks):
            step = c.mod.read(g4j_plan.chunk_dir(c.folder, trial, j), "worker")
            self.assertEqual(step["request"], rid)
            self.assertEqual(step["kv_checked"], split)
            self.assertEqual(step["reuse_request"], reuse.req_id)
            self.assertEqual(step["reuse_hit"], CFG.end)
            self.assertEqual(step["calls"], 2 * CFG.layers + 2 if split else 0)
            self.assertEqual(len(step["top1"]), 2 if split and chunks == 2 and not j else 3)

    def test_two_scheduled_chunks_native_and_split(self):
        self._run(2)

    def test_one_scheduled_chunk_native_and_split(self):
        self._run(1)

    def test_first_chunk_corruption_detected_at_reuse(self):
        with self.assertRaisesRegex(RuntimeError, "readback"):
            self._run(2, corrupt=8)
        self.assertFalse((trial_dir(self.case.folder, self.case.sequence[0]) / "worker.json").exists())

    def test_second_chunk_corruption_detected_at_reuse(self):
        with self.assertRaisesRegex(RuntimeError, "readback"):
            self._run(2, corrupt=11)
        self.assertFalse((trial_dir(self.case.folder, self.case.sequence[0]) / "worker.json").exists())

    def test_cannot_continue_before_synchronous_sampling(self):
        c = self.case
        c.worker._g2_root = c.worker._g2_folder = c.folder
        c.worker._g2_plan, c.worker._g2_stack = c.plan, nullcontext()
        c.worker._g2_step = NS(sampled=False, intermediate=True)
        with self.assertRaisesRegex(ValueError, "before synchronous mixed sampling"):
            c.worker.execute_model(NS(num_scheduled_tokens={"append": 4}))
        self.assertTrue((c.folder / "skipped.json").is_file())

    def test_sampler_checks_decode_rows_and_requires_final_append_row(self):
        c = self.case
        step = c.mod.MixedAppend(c.folder, c.model, c.armed, c.output.scheduled_new_reqs[0], {}, CFG)
        step.n = 2
        step.last = c.expected[[0, 1, -1]]
        step.record.update(chunks=2, chunk_index=0)
        with step.sampler():
            with self.assertRaisesRegex(ValueError, "Sampler did not select"):
                c.model.compute_logits(step.last[[1, 0]])
            step.record["chunk_index"] = 1
            with self.assertRaisesRegex(ValueError, "Sampler did not select"):
                c.model.compute_logits(step.last[:2])
            self.assertTrue(torch.equal(c.model.compute_logits(step.last), 2 * step.last.float()))

    def test_new_admission_validates_full_prompt_including_future_tokens(self):
        c = self.case
        trial = dict(suffix=8, chunks=2)
        c.worker._trial, c.worker._layout = trial, CFG
        cfg = g4j_plan.layout(CFG, trial, 0)
        c.output.num_scheduled_tokens["append"] = 4
        c.output.total_num_scheduled_tokens = 6
        c.prompt[-1] += 1
        with self.assertRaisesRegex(ValueError, "not the armed"):
            c.worker._admit(c.output, c.armed, cfg)

    def test_cached_continuation_requires_exact_identity_and_prefix(self):
        c = self.case
        cfg = g4j_plan.layout(CFG, dict(suffix=8, chunks=2), 1)
        first = NS(armed=c.armed, record=dict(request="run", peers=["a", "b"]), layout=NS(end=cfg.prefix))
        cached = NS(req_ids=["a", "run", "b"], num_computed_tokens=[5, 12, 3])
        output = NS(
            num_scheduled_tokens={"run": 4, "b": 1, "a": 1},
            total_num_scheduled_tokens=6,
            scheduled_cached_reqs=cached,
            scheduled_spec_decode_tokens={},
            scheduled_new_reqs=[],
        )
        check = self.mod.continuation
        self.assertEqual(check(output, first, c.armed, cfg), ("run", ["b", "a"]))
        for obj, field, bad in (
            (output, "num_scheduled_tokens", {"run": 4, "a": 1, "x": 1}),
            (output, "scheduled_new_reqs", [NS(req_id="run")]),
            (output, "preempted_req_ids", {"b"}),
            (output, "scheduled_spec_decode_tokens", {"a": [2]}),
            (cached, "resumed_req_ids", {"run"}),
            (cached, "req_ids", ["a", "other", "b"]),
            (cached, "num_computed_tokens", [12, 5, 3]),
        ):
            with self.subTest(field=field), patch.object(obj, field, bad, create=True), self.assertRaises(ValueError):
                check(output, first, c.armed, cfg)
