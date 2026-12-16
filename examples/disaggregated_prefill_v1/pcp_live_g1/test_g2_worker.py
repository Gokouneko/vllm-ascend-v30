# SPDX-License-Identifier: Apache-2.0
"""Run a warm D/H exchange, a mixed step, delayed sampling and reuse with CPU model copies."""

from __future__ import annotations

import importlib
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, nullcontext
from copy import deepcopy
from functools import partial
from pathlib import Path
from queue import Queue
from types import SimpleNamespace as NS
from unittest.mock import patch

import g1_split
import g2_transport
import torch
from g1_verify import digest
from g2_verify import MIXED, WARM
from g21_runtime import DEFERRED
from test_g1_split import Wire, cpu_fia
from test_g2_execution import MixedModelFixture, cpu_mixed
from test_g2_layout import CFG


class Runner:
    def execute_model(self, output):
        if not hasattr(output, "inputs"):
            return None
        self.hidden = self.model_runner.get_model()(*output.inputs)
        return self.hidden

    def sample_tokens(self):
        return self.model_runner.get_model().compute_logits(self.hidden[[0, 1, -1]])


class WorkerFixture(MixedModelFixture):
    def setUp(self):
        super().setUp()
        stack = self.stack = ExitStack()
        self.addCleanup(stack.close)
        self.folder = Path(stack.enter_context(tempfile.TemporaryDirectory())) / "C"
        self.folder.mkdir()
        stack.enter_context(patch.object(Path, "cwd", return_value=self.folder))
        modules = {
            "torch_npu": NS(npu_fused_infer_attention_score=cpu_fia),
            "vllm.config": NS(set_current_vllm_config=lambda *_: nullcontext()),
            "vllm.forward_context": NS(
                get_forward_context=lambda: NS(attn_metadata=self.metadata),
                set_forward_context=lambda *a, **kw: nullcontext(),
            ),
            "vllm_ascend.worker.worker": NS(NPUWorker=Runner),
            "vllm_ascend.ops.rotary_embedding": NS(update_cos_sin=lambda p: None),
            "vllm_ascend.attention.attention_mask": NS(
                AttentionMaskBuilder=lambda dev: NS(get_splitfuse_attn_mask=lambda: None)
            ),
        }
        stack.enter_context(patch.dict(sys.modules, modules))
        mod = self.mod = importlib.import_module("g2_worker")
        stack.enter_context(patch.object(mod, "G1", CFG))
        stack.enter_context(patch.object(g1_split, "G1", CFG))
        stack.enter_context(patch.object(mod, "owner_state", return_value=dict(model="tiny", visible="9")))
        self.worker = mod.G2Worker()
        self.worker.model_runner = NS(get_model=lambda: self.model)
        self.plan = dict(mode="C", port=29587, model="tiny", background=2)
        self.prompt = [7] * CFG.prefix + self.ids[2:].tolist()
        self.armed = dict(
            **self.plan,
            prompt_sha256=digest(self.prompt),
            background_requests=[dict(request_id="a0", response_id="b0"), dict(request_id="a1", response_id="b1")],
        )
        self.output = NS(
            num_scheduled_tokens={"append": 8, "cmpl-b1-0": 1, "cmpl-a0-1": 1},
            total_num_scheduled_tokens=10,
            scheduled_new_reqs=[NS(req_id="append", prompt_token_ids=self.prompt, num_computed_tokens=CFG.prefix)],
            scheduled_cached_reqs=NS(req_ids=["cmpl-a0-1", "cmpl-b1-0"]),
            scheduled_spec_decode_tokens={},
            inputs=(self.ids, self.positions),
        )


class TestWorker(WorkerFixture):
    def test_admission(self):
        self.assertEqual(self.mod.admit(self.output, self.armed)[1], ["cmpl-b1-0", "cmpl-a0-1"])
        for field, invalid in (
            ("scheduled_cached_reqs", NS(req_ids=["cmpl-b1-0", "stranger"])),
            ("preempted_req_ids", {"someone"}),
            ("scheduled_spec_decode_tokens", {"cmpl-b1-0": [2]}),
            ("total_num_scheduled_tokens", 9),
        ):
            with (
                self.subTest(field=field),
                patch.object(self.output, field, invalid, create=True),
                self.assertRaises(ValueError),
            ):
                self.mod.admit(self.output, self.armed)
        self.armed["background_requests"][1] = self.armed["background_requests"][0]
        with self.assertRaisesRegex(ValueError, "repeated"):
            self.mod.admit(self.output, self.armed)

    def test_abort_before_helper_receive(self):
        mod = self.mod
        step = mod.MixedAppend(self.folder, self.model, self.armed, self.output.scheduled_new_reqs[0], {}, CFG)
        step.prepare(["p0", "p1"], torch.tensor([1, 5, 6, 8]), None)
        with self.assertRaisesRegex(ValueError, "pages were replaced"), step.model_step():
            self.model(*self.output.inputs)
        self.assertFalse((self.folder / "entry.json").exists())
        self.assertNotIn("forward", vars(self.model))

    def test_native_forward_preserves_inline_sampler_and_records_no_traffic(self):
        mod = self.mod
        armed = dict(self.armed, mode="B1")
        step = mod.MixedAppend(self.folder, self.model, armed, self.output.scheduled_new_reqs[0], {}, CFG)
        step.prepare(["p0", "p1"], self.layout.pages[:4], None)
        expected = self.oracle([layer.kv_cache.clone() for layer in self.layers])

        def native(ids, positions):
            self.assertTrue(torch.equal(ids, self.ids))
            self.assertTrue(torch.equal(positions, self.positions))
            for layer in self.model.model.layers:
                layer.self_attn.qkv_proj(expected)
            return expected

        with patch.object(self.model, "forward", native), step.model_step(), step.sampler():
            rows = self.model(*self.output.inputs)
            with self.assertRaisesRegex(ValueError, "Sampler did not select"):
                self.model.compute_logits(rows[-1:])
            sampled = self.model.compute_logits(rows[[0, 1, -1]])
        self.assertEqual(sampled.argmax(-1).tolist(), step.record["top1"])
        self.assertEqual(step.record["counts"], [10, 10])
        self.assertEqual(step.record["calls"], 0)
        self.assertNotIn("compute_logits", vars(self.model))

    def test_mixed_then_delayed_sampler_and_reuse(self):
        self.exercise_split(None)

    def test_inline_g21(self):
        self.exercise_split("C0")

    def test_deferred_g21(self):
        self.exercise_split("C1")

    def test_deferred_rehearsal_g21(self):
        self.exercise_split("C2")

    def exercise_split(self, label):
        mod = self.mod
        request = {"request": "prime"}
        if label:
            self.folder = self.folder.parent / label / "C"
            self.folder.mkdir(parents=True)
            self.stack.enter_context(patch.object(Path, "cwd", return_value=self.folder))
            mod.save(self.folder / "g21.json", dict(label=label))
            request["g21_label"] = label
        helper = deepcopy(self.model)
        peer = NS(model_runner=NS(get_model=lambda: helper), vllm_config=NS())
        ready = dict(model="tiny", visible="10", helper_model=True)
        mod.save(self.folder / "ready.json", ready)
        mod.save(self.folder / "g2.json", self.plan)
        queues = [Queue(), Queue()]
        d, h = (Wire(rank, queues) for rank in (0, 1))
        self.stack.enter_context(patch.object(mod, "link", return_value=nullcontext(d)))
        self.stack.enter_context(patch.object(g2_transport, "link", return_value=nullcontext(h)))
        cpu = partial(mod.execution.MixedForward, attention=cpu_mixed)
        self.stack.enter_context(patch.object(mod.execution, "MixedForward", cpu))
        md = NS(
            num_actual_tokens=1,
            causal=True,
            seq_lens_list=[CFG.prefix],
            actual_seq_lengths_q=[1],
            block_tables=self.md.block_tables[-1:],
            slot_mapping=torch.tensor([15]),
        )
        oracle = self.oracle([layer.kv_cache.clone() for layer in self.layers])
        with ThreadPoolExecutor(max_workers=1) as pool:
            task = pool.submit(g2_transport.run_helper, peer, request, self.plan["port"], lambda _: ready)
            try:
                prime = NS(num_scheduled_tokens={"prime": 1}, inputs=(torch.tensor([7]), torch.tensor([7])))
                with (
                    patch.dict(self.metadata, dict.fromkeys(self.metadata, md)),
                    patch.object(self.model, "forward", lambda *args: None),
                ):
                    self.worker.execute_model(prime)
                mod.save(self.folder / "armed.json", self.armed)
                self.worker.execute_model(self.output)
                self.assertFalse(self.worker._g2_step.sampled)
                logits = self.worker.sample_tokens()
                self.assertTrue(torch.equal(logits, 2 * oracle[[0, 1, -1]].float()))
                self.worker.execute_model(NS(num_scheduled_tokens={"a": 1}, scheduled_new_reqs=[]))
                self.assertEqual(self.worker._g2_channel is d, label in DEFERRED)
                if label in DEFERRED:
                    self.assertFalse(task.done())
                    self.assertFalse((self.folder / "release.json").exists())
                reuse = NS(req_id="reuse", prompt_token_ids=self.prompt + [1, 2], num_computed_tokens=CFG.end)
                self.worker.execute_model(NS(num_scheduled_tokens={"reuse": CFG.block}, scheduled_new_reqs=[reuse]))
                self.assertIsNone(self.worker._g2_channel)
                result = task.result(timeout=5)
            finally:
                # A failing assertion before admission must not park the helper in the 540-second wait.
                if not task.done():
                    (self.folder / "skipped.json").touch()
        self.assertEqual(result["counts"], [4, 4])
        self.assertEqual(result["calls"], 2 * CFG.layers + 2)
        evidence = mod.read(self.folder, "worker")
        if label:
            for endpoint in (evidence, result):
                self.assertEqual(endpoint["g21_label"], label)
                self.assertEqual(endpoint["teardown_phase"], "reuse" if label in DEFERRED else "mixed")
                self.assertEqual(len(endpoint["broadcasts"]["exchange_ms"]), 2 * CFG.layers + 2)
            self.assertEqual("rehearsal_ms" in mod.read(self.folder, "warm_helper"), label == "C2")
            self.assertEqual(result.get("release_request"), "reuse" if label in DEFERRED else None)
        self.assertEqual(evidence["counts"], [6, 6])
        self.assertEqual(evidence["top1"], logits.argmax(dim=-1).tolist())
        self.assertTrue(evidence["kv_checked"])
        self.assertEqual(evidence["reuse_hit"], CFG.end)
        self.assertEqual(evidence["rx_bytes"], result["tx_bytes"])
        self.assertEqual(evidence["tx_bytes"], result["rx_bytes"])

    def test_full_size_protocol(self):
        from math import prod

        from g1_split import Layout

        wire = g2_transport.wire(Layout())
        for transfers, expected in ((wire[:29], WARM), (wire[29:], MIXED)):
            sizes = [0, 0]
            for src, shape, dtype in transfers:
                sizes[src] += prod(shape) * torch.empty((), dtype=getattr(torch, dtype)).element_size()
            self.assertEqual((len(transfers), *sizes), expected)
