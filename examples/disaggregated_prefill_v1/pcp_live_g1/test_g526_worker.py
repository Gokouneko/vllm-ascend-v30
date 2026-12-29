# SPDX-License-Identifier: Apache-2.0
"""Validate two and four cached PCP forwards, decode-only sampling, and reuse on CPU."""

import importlib
import sys
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from functools import partial
from types import SimpleNamespace as NS
from unittest.mock import patch

import launch_g5
import test_g22_worker
import test_g513_worker
import test_g524_worker
import torch
from g1_split import Layout, gather
from g1_verify import digest
from g2_bootstrap import engine
from g5_plan import resolve, topology, trials
from test_g2_execution import cpu_mixed
from test_g2_worker import Runner, WorkerFixture
from test_g5_execution import extend_mixed
from test_launch_g1 import SHADOW


class TestG526Worker(WorkerFixture):
    def setUp(self):
        super().setUp()
        self.g5 = importlib.import_module("g5_worker")
        # Use 32 append tokens, enough for four ranks and up to four chunks.
        self.cfg = extend_mixed(self, half=16)
        self.full = self.ids, self.positions, self.md.slot_mapping
        self.prompt = [7] * self.cfg.prefix + self.ids[2:].tolist()
        self.output.scheduled_new_reqs[0].prompt_token_ids = self.prompt
        self.armed.update(suffix=32, prompt_sha256=digest(self.prompt))
        # Reserve three more pages for the two decodes to advance by four tokens.
        first = self.layers[0].kv_cache.shape[1]
        for layer in self.layers:
            pool = layer.kv_cache
            layer.kv_cache = torch.cat((pool, pool.new_zeros(2, 3, *pool.shape[2:])), dim=1)
        self.md.block_tables[0, 3] = first
        self.md.block_tables[1, 2:4] = torch.arange(first + 1, first + 3)

    def test_production_step_geometry(self):
        from g526_worker import chunk_view

        args = ["--dry-run", "--exp-dir", str(SHADOW), "--model", "/local/qwen", "--out", str(self.folder)]
        for stage, count in (("--g526", 1), ("--g526", 4), ("--g527", 1), ("--g527", 2)):
            worker = self.g5.G5Worker()
            with patch.object(sys, "path", sys.path[:]):
                worker._spec = vars(launch_g5.parse([*args, stage, "--chunks", str(count)]))
            worker._trials = trials(worker._spec)
            pool = topology(worker._spec)
            for trial in worker._trials:
                worker._index = trial["index"]
                worker._route = resolve(pool, trial, 8192)
                local = trial["prefix_phase"] == "native"
                self.assertEqual(worker._hot_options()["hot_method"], "native" if local else "gather")
                self.assertEqual(worker._prefix_options()["prefix_phase"], trial["prefix_phase"])
                self.assertIs(worker._chunked(), count > 1)
                if count == 1:
                    self.assertEqual(worker._route.shard, 8192 if local else 2048)
                    continue
                size = 8192 // count
                for j in range(count):
                    cfg, route, fields = chunk_view(Layout(half=4096), worker._route, j, count)
                    self.assertEqual((cfg.prefix, cfg.end), (8192 + j * size, 8192 + (j + 1) * size))
                    self.assertEqual(fields["chunks"], count)
                    self.assertEqual(route.shard, size if local else size // 4)
                    self.assertEqual(route.order, worker._route.order)

    def group(self, phase, audit, chunks=4):
        native = phase == "native"
        width = 1 if native else 4
        if native:
            self.plan["mode"] = self.armed["mode"] = "B1"
        check = "native" if native else "batched" if audit else "no_readback"
        workers = test_g513_worker.TestPrefixControl.workers(self, width, check)
        route = engine("groups").FixedGroups(range(8), {32: width}, self.cfg.block).route(7, 32)
        for worker in workers:
            worker._route = route
            worker._g2_root = self.folder
            worker._g2_step = None
            worker._select = lambda: True
        # Reuse the four-worker transport, replacing only the fixture's fixed eight-token route.
        with (
            patch.object(test_g524_worker, "CFG", self.cfg),
            patch.object(test_g513_worker.TestPrefixControl, "workers", return_value=workers),
        ):
            stage = "g527" if chunks == 2 else "g526"
            test_g524_worker.TestG524Worker.tiny_group(self, phase, audit, stage)
        owner = workers[0]
        owner._spec["chunks"] = chunks
        owner._trials[0].update(
            chunks=chunks, suffix=32, owner=7, g521_width=width, mode=self.plan["mode"], background=2
        )
        if chunks > 1:
            for j in range(chunks):
                (self.folder / f"chunk-{j}").mkdir()
        if native:
            owner._trials[0].update(arm="native", prefix_method="native")
            owner._hot_options = lambda: dict(hot_method="native", poll_ms=0)
            for layer in self.layers:
                attention = partial(test_g22_worker.TestG22Worker._native_mixed_attention, self, layer)
                self.stack.enter_context(patch.object(layer, "forward", attention))
        return workers

    def schedule(self, j, size=8, decode_ids=None):
        ids, positions, slots = self.full
        span = slice(2 + j * size, 2 + (j + 1) * size)
        prefix = self.cfg.prefix + j * size
        self.ids = torch.cat((ids[:2] if decode_ids is None else decode_ids, ids[span]))
        self.positions = torch.cat((positions[:2] + j, positions[span]))
        self.md.num_actual_tokens = size + 2
        self.md.actual_seq_lengths_q[-1] = size + 2
        self.md.seq_lens_list = [5 + j, 4 + j, prefix + size]
        rows = self.positions[:2]
        block = self.cfg.block
        pages = self.md.block_tables[torch.arange(2), rows // block]
        self.md.slot_mapping = torch.cat((pages * block + (rows % block).int(), slots[span]))
        output = deepcopy(self.output)
        output.inputs = self.ids, self.positions
        output.total_num_scheduled_tokens = size + 2
        a, b = output.scheduled_cached_reqs.req_ids
        output.num_scheduled_tokens = {a: 1, "append": size, b: 1}
        if j:
            output.scheduled_new_reqs = []
            output.scheduled_cached_reqs = NS(req_ids=[a, "append", b], num_computed_tokens=[4 + j, prefix, 3 + j])
        return output

    def exercise(self, phase, audit, *, chunks=4, corrupt=None):
        owner, *helpers = self.group(phase, audit, chunks)
        size = 32 // chunks
        pools = [layer.kv_cache.clone() for layer in self.layers]
        # The last append hidden state must equal a single unsplit attention over the entire suffix.
        full = self.oracle([p.clone() for p in pools])
        helper_history = {}
        run_helper = self.g5.execution.helper_forward

        def collect(model, wire, cfg, width, rank, prefixes, rotary, **options):
            helper_history[rank, cfg.prefix] = [p.clone() for p in prefixes]

            def attention(q, kv, table, lengths, ends, scale, layout):
                # Later ranks are retained for future chunks only. The attention view must end at this rank.
                visible = cfg.prefix + (rank + 1) * (size // width)
                self.assertEqual((lengths, ends), ([visible], [size // width]))
                self.assertTrue(all(len(x) * cfg.block == visible and x.is_contiguous() for x in kv))
                return cpu_mixed(q, kv, table, lengths, ends, scale, layout)

            return run_helper(model, wire, cfg, width, rank, prefixes, rotary, attention=attention, **options)

        with patch.object(self.g5.execution, "helper_forward", collect), ThreadPoolExecutor(max_workers=3) as pool:
            tasks = [pool.submit(h._help, "wake") for h in helpers]
            for h in helpers:
                self.g5.wait_record(self.folder, f"join-{h._device}", 3)
            test_g524_worker.TestG524Worker.prime(self, owner)
            if phase == "append":
                owner._trial_link.assert_not_called()
            decode_ids = None
            for j in range(chunks):
                output = self.schedule(j, size, decode_ids)
                expected = self.oracle(pools)
                owner.execute_model(output)
                if not j:
                    output.scheduled_new_reqs[0].prompt_token_ids[-1] += 1
                step = owner._g2_step
                self.assertFalse(step.sampled)
                self.assertEqual(step.intermediate, j < chunks - 1)
                if step.intermediate and j != 1:
                    with patch.object(Runner, "sample_tokens", lambda r: self.model.compute_logits(r.hidden[:2])):
                        logits = owner.sample_tokens()
                    self.assertTrue(torch.equal(logits, 2 * expected[:2].float()))
                else:
                    logits = owner.sample_tokens()
                    self.assertTrue(torch.equal(logits, 2 * expected[[0, 1, -1]].float()))
                    if not step.intermediate:
                        self.assertTrue(torch.equal(logits[-1], 2 * full[-1].float()))
                # The runner may retain the intermediate prefill logit. Only decodes feed the next batch.
                decode_ids = logits[:2].argmax(-1).int()
                self.assertTrue(step.sampled)
                self.assertEqual(step.record["counts"], [2 + size // owner._route.width] * len(self.layers))
                for layer, reference in zip(self.layers, pools):
                    self.assertTrue(torch.equal(layer.kv_cache, reference))
            for task in tasks:
                task.result(timeout=5)

        if helpers:
            for worker in (owner, *helpers):
                worker._trial_link.assert_called_once()
            self.assertEqual(len(helper_history), len(helpers) * chunks)
            for (_, prefix), history in helper_history.items():
                pages = self.layout.pages[: prefix // self.cfg.block]
                self.assertEqual(len(history), len(self.layers))
                for actual, reference in zip(history, pools):
                    self.assertTrue(torch.equal(actual, gather(reference, pages)))
        else:
            owner._trial_link.assert_not_called()
        if corrupt is not None:
            page = self.layout.pages[(self.cfg.prefix + corrupt * size) // self.cfg.block]
            self.layers[-1].kv_cache[1, page, 0, 0, 0] += 1
        reuse = NS(req_id="reuse", prompt_token_ids=self.prompt + [1, 2], num_computed_tokens=self.cfg.end)
        owner.execute_model(NS(num_scheduled_tokens={"reuse": self.cfg.block}, scheduled_new_reqs=[reuse]))
        self.assertTrue(owner._g2_done)
        self.assertFalse(hasattr(owner, "_g526"))
        self.assertIsNone(owner._g2_step)
        for j in range(chunks):
            folder = self.folder if chunks == 1 else self.folder / f"chunk-{j}"
            row = self.g5.read(folder, "worker")
            self.assertIs(row["kv_checked"], audit)
            self.assertEqual(row["reuse_hit"], self.cfg.end)
            self.assertEqual(row["scheduled"], size + 2)
            self.assertEqual(row["prompt_sha256"], digest(self.prompt))
            self.assertEqual(len(row["top1"]), 3 if j in (1, chunks - 1) else 2)
            self.assertEqual("warm_start_ns" in row["g512"], j == 0)
            if chunks > 1:
                self.assertEqual((row["chunks"], row["chunk_size"]), (chunks, size))
                self.assertEqual(row["chunk_prefix"], self.cfg.prefix + j * size)
                self.assertEqual(row["chunk_index"], j)
            for rank, h in enumerate(helpers, 1):
                peer = self.g5.read(folder, f"helper-{h._device}")
                self.assertEqual(peer["counts"], [size // 4] * len(self.layers))
                self.assertEqual(peer["shard_sha256"], row["shard_hashes"][rank])
                self.assertEqual(peer["g515"]["kv_calls"], len(self.layers))
                if audit:
                    self.assertEqual(peer["g515"]["gathered_sha256"], row["g515"]["gathered_sha256"])

    def test_two_step_late_audit(self):
        self.exercise("append", True, chunks=2)

    def test_two_step_early_timed(self):
        self.exercise("prime", False, chunks=2)

    def exercise_g539(self, chunks, audit):
        # Keep the tiny CPU model, exercising the real MoE context, history and readback policy per chunk.
        workers = self.group("prime", audit, chunks)
        spec = workers[0]._spec
        del spec["g527" if chunks == 2 else "g526"]
        spec.update(g520=True, g535_moe=True, g536_graph=True, g536_low_memory=True, g539_chunked=True)
        ctx = NS(additional_kwargs={})
        with (
            patch.object(self, "group", return_value=workers),
            patch.object(self.g5._MoeAppend, "architecture", type(self.model).__name__),
            patch.object(self.g5, "_check_moe_replica"),
            patch.object(self.g5, "get_forward_context", return_value=ctx),
            patch.object(self.g5, "_MoeGroupForward", partial(self.g5._MoeGroupForward, attention=cpu_mixed)),
        ):
            self.exercise("prime", audit, chunks=chunks)
        self.assertEqual(ctx.additional_kwargs, {})
        for j in range(chunks):
            trace = self.g5.read(self.folder / f"chunk-{j}", "worker")["g512"]
            self.assertEqual(trace["reference_storage"], "cpu" if audit else "none")
            self.assertEqual(trace["retained_tensors"], 2 * len(self.layers) if audit else 0)

    def test_g539_four_step_cpu_references(self):
        self.exercise_g539(4, True)

    def test_g539_two_step_no_readback(self):
        self.exercise_g539(2, False)

    def test_g530_receipts_on_owner_and_all_helpers(self):
        from contextlib import contextmanager

        workers = self.group("prime", False, chunks=2)
        for w in workers:
            w._spec["g530_profile"] = True
            w._trials[0].update(
                slot="early1",
                warmup=False,
                iteration=1,
                hot_method="gather",
                mode="C",
                g521_width=4,
                prefix_phase="prime",
                check="no_readback",
                prefix_audit=False,
            )

        @contextmanager
        def profile(model, transfer, layers):
            timer = NS(rank=None, closed=False)

            def attach(step):
                self.assertIs(step.transfer, transfer)
                timer.rank = step.rank

            def receipt():
                self.assertTrue(timer.closed)
                return dict(layers=layers, rank=timer.rank)

            timer.wrap_step, timer.receipt = attach, receipt
            yield timer
            timer.closed = True

        with patch.object(self, "group", return_value=workers), patch("g530_probe.profile", profile):
            self.exercise("prime", False, chunks=2)
        for j in range(2):
            for rank, worker in enumerate(workers):
                row = self.g5.read(self.folder / f"chunk-{j}", f"helper-{worker._device}" if rank else "worker")
                self.assertEqual(row["g530"], dict(rank=rank, layers=[0, 6, 12, 18, 24]))

    def test_two_step_local(self):
        self.exercise("native", False, chunks=2)

    def test_two_step_first_chunk_corruption_rejected_at_reuse(self):
        with self.assertRaisesRegex(RuntimeError, "readback"):
            self.exercise("prime", True, chunks=2, corrupt=0)

    def test_stage_and_trial_must_agree_on_steps(self):
        worker = self.g5.G5Worker()
        worker._index = 0
        for stage, count, trial_count in (("g526", 2, 2), ("g527", 4, 4), ("g527", 2, 1)):
            worker._spec = {stage: True, "chunks": count}
            worker._trials = [dict(chunks=trial_count)]
            with self.assertRaisesRegex(ValueError, "step count"):
                worker._chunked()

    def test_four_step_late_audit(self):
        self.exercise("append", True)

    def test_four_step_early_timed(self):
        self.exercise("prime", False)

    def test_four_step_local(self):
        self.exercise("native", False)

    def test_single_step_control(self):
        self.exercise("append", False, chunks=1)

    def test_first_chunk_corruption_rejected_at_reuse(self):
        with self.assertRaisesRegex(RuntimeError, "readback"):
            self.exercise("prime", True, corrupt=0)

    def test_final_chunk_corruption_rejected_at_reuse(self):
        with self.assertRaisesRegex(RuntimeError, "readback"):
            self.exercise("append", True, corrupt=3)

    def first_chunk(self):
        owner = self.group("native", False)[0]
        test_g524_worker.TestG524Worker.prime(self, owner)
        owner.execute_model(self.schedule(0))
        return owner

    def test_next_chunk_requires_previous_decode_sampling(self):
        owner = self.first_chunk()
        with self.assertRaisesRegex(ValueError, "before synchronous mixed sampling"):
            owner.execute_model(self.schedule(1))

    def second_chunk(self):
        owner = self.first_chunk()
        logits = owner.sample_tokens()
        return owner, self.schedule(1, decode_ids=logits[:2].argmax(-1).int())

    def test_replaced_pages_from_first_chunk_rejected(self):
        owner, output = self.second_chunk()
        start = self.cfg.prefix // self.cfg.block
        pages = self.md.block_tables[-1, start : start + 2]
        pages[:] = pages.flip(0)
        with self.assertRaisesRegex(ValueError, "pages were replaced"):
            owner.execute_model(output)
        self.assertFalse((self.folder / "chunk-1" / "entry.json").is_file())

    def test_wrong_cached_prefix_rejected_before_next_forward(self):
        owner, output = self.second_chunk()
        output.scheduled_cached_reqs.num_computed_tokens[1] -= self.cfg.block
        with self.assertRaisesRegex(ValueError, "cached tokens"):
            owner.execute_model(output)
        self.assertFalse((self.folder / "chunk-1" / "entry.json").is_file())

    def test_admission_checks_unscheduled_prompt_tail_before_transfer(self):
        owner = self.group("append", False)[0]
        test_g524_worker.TestG524Worker.prime(self, owner)
        output = self.schedule(0)
        output.scheduled_new_reqs[0].prompt_token_ids[-1] += 1
        with self.assertRaisesRegex(ValueError, "armed"):
            owner.execute_model(output)
        owner._trial_link.assert_not_called()
