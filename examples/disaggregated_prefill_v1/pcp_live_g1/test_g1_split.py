# SPDX-License-Identifier: Apache-2.0
"""CPU numerical test of the actual split/commit code using two small model copies."""

from __future__ import annotations

import importlib
import json
import sys
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from copy import deepcopy
from pathlib import Path
from queue import Queue
from types import SimpleNamespace as NS
from unittest.mock import patch

import torch
from g1_split import Layout, check_pages, commit, gather, helper_forward
from g1_verify import digest

L = Layout(prefix=8, half=4, block=2, layers=3, kv_heads=1, dim=4, hidden=8)
PAGES = torch.tensor([6, 1, 8, 3, 5, 2, 4, 7])
SLOTS = (PAGES[4:, None] * 2 + torch.arange(2)).flatten()
SCALE = 0.5


class AscendAttentionBackendImpl:
    scale = SCALE

    def do_kv_cache_update(self, layer, key, value, kv_cache, slot_mapping):
        for dst, src in zip(kv_cache, [key, value]):
            dst.flatten(0, 1)[slot_mapping] = src


class Attention(torch.nn.Module):
    """Unsplit oracle. Compute each row separately with exactly the allowed prefix."""

    def __init__(self, index):
        super().__init__()
        self.layer_name = str(index)
        self.impl = AscendAttentionBackendImpl()
        self.kv_cache = [torch.randn(10, 2, 1, 4, dtype=torch.bfloat16) for _ in range(2)]

    def forward(self, query, key, value):
        self.impl.do_kv_cache_update(self, key.view(-1, 1, 4), value.view(-1, 1, 4), self.kv_cache, SLOTS)
        k, v = gather(self.kv_cache, PAGES).float().squeeze(2).unbind()
        rows = []
        for i, q in enumerate(query.float().view(-1, 2, 4)):
            n = L.prefix + i + 1
            weights = torch.softmax(q @ k[:n].T * SCALE, -1)
            rows.append((weights @ v[:n]).flatten())
        return torch.stack(rows).bfloat16()


class Qwen3ForCausalLM(torch.nn.Module):
    """Small nonlinear model with position-dependent Q/K and independent layer caches."""

    def __init__(self):
        super().__init__()
        self.model = NS(
            layers=[NS(self_attn=NS(attn=Attention(i), qkv_proj=torch.nn.Identity())) for i in range(L.layers)]
        )

    def forward(self, input_ids, positions):
        hidden = torch.sin(input_ids[:, None].float() + torch.arange(8)).bfloat16()
        for layer in self.model.layers:
            a = layer.self_attn
            x = a.qkv_proj(hidden)
            q = (x.float() + positions[:, None] / 32).bfloat16()
            hidden = x + a.attn(q, q[:, :4], x[:, 4:])
        return torch.nn.functional.normalize(hidden.float(), dim=-1).bfloat16()

    def compute_logits(self, hidden_states):
        return hidden_states.float() * 2


def cpu_fia(query, key, value, **kw):
    # Interpret the NPU kernel arguments on CPU. A left-aligned mask would fail the oracle.
    n = kw["actual_seq_lengths_kv"][0]
    width = len(query)
    if (kw["sparse_mode"], kw["input_layout"], kw["actual_seq_lengths"], kw["block_size"]) != (3, "TND", [width], 2):
        raise AssertionError("FIA layout or causal mode")
    q = query.transpose(0, 1).float()
    k, v = [x[kw["block_table"].flatten()].reshape(1, n, 4).float() for x in (key, value)]
    mask = torch.arange(n)[None, :] <= torch.arange(n - width, n)[:, None]
    result = torch.nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=mask, scale=kw["scale"])
    return result.transpose(0, 1).bfloat16(), None


class Wire:
    def __init__(self, rank, queues):
        self.rank, self.queues = rank, queues
        self.tx_bytes = self.rx_bytes = self.calls = 0
        self.exchange_ms = 0

    def __call__(self, src, shape, payload=None):
        if src == self.rank:
            self.queues[src].put(payload.clone())
            self.tx_bytes += payload.numel() * payload.element_size()
        else:
            payload = self.queues[src].get(timeout=5)
            self.rx_bytes += payload.numel() * payload.element_size()
        self.calls += 1
        if payload.shape != shape:
            raise AssertionError("wire shape")
        return payload


class SplitFixture(unittest.TestCase):
    def setUp(self):
        self.orig_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        self.addCleanup(torch.set_num_threads, self.orig_threads)
        torch.manual_seed(19884)
        self.model = Qwen3ForCausalLM()
        self.layers = [x.self_attn.attn for x in self.model.model.layers]
        self.md = NS(
            num_actual_tokens=8,
            causal=True,
            actual_seq_lengths_q=[8],
            seq_lens_list=[16],
            block_tables=PAGES[None, :].clone(),
            slot_mapping=SLOTS.clone(),
        )
        self.metadata = {m.layer_name: self.md for m in self.layers}
        modules = {
            "torch_npu": NS(npu_fused_infer_attention_score=cpu_fia),
            "vllm.forward_context": NS(get_forward_context=lambda: NS(attn_metadata=self.metadata)),
            "vllm_ascend.worker.worker": NS(NPUWorker=object),
            "vllm_ascend.ops.rotary_embedding": NS(update_cos_sin=lambda p: None),
            "vllm_ascend.attention.attention_mask": NS(
                AttentionMaskBuilder=lambda dev: NS(get_splitfuse_attn_mask=lambda: None)
            ),
        }
        patcher = patch.dict(sys.modules, modules)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.worker = importlib.import_module("g1_worker")
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.worker.save(self.folder / "ready.json", dict(helper_model=True, visible="10", model="tiny"))
        self.ids = torch.arange(16)
        self.positions = torch.arange(8, 16)

    def step(self, mode, cls=None):
        return (cls or self.worker.Append)(
            self.folder,
            self.model,
            dict(mode=mode, port=1, prompt_sha256=digest(self.ids.tolist())),
            NS(req_id="req", prompt_token_ids=self.ids.tolist()),
            dict(visible="9", model="tiny"),
            L,
        )


class TestSplit(SplitFixture):
    def test_numerical_split_and_sampling(self):
        helper = deepcopy(self.model)
        original = deepcopy(self.model)
        before = [tuple(t.clone() for t in m.kv_cache) for m in self.layers]
        ref = self.step("B1")
        with ref.model_step():
            expected = self.model(input_ids=self.ids[8:], positions=self.positions)
        self.assertEqual(ref.record["counts"], [8] * 3)
        refkv = [gather(m.kv_cache, PAGES) for m in self.layers]
        self.model = original
        self.layers = [x.self_attn.attn for x in self.model.model.layers]
        step = self.step("C")
        queues = [Queue(), Queue()]
        d, h = [Wire(rank, queues) for rank in (0, 1)]

        def peer():
            ids = h(0, (4,))
            last, counts = helper_forward(helper, ids, self.positions[4:], h, L)
            h(1, (1, 8), last)
            return counts

        with ThreadPoolExecutor(max_workers=1) as pool, patch.object(self.worker, "link", lambda *_: nullcontext(d)):
            future = pool.submit(peer)
            with step.model_step():
                actual = self.model(input_ids=self.ids[8:], positions=self.positions)
            self.assertEqual(future.result(), [4] * 3)
        self.assertEqual(step.record["counts"], [4] * 3)
        self.assertEqual(d.calls, 8)
        self.assertEqual(step.record["prefix_sha256"], ref.record["prefix_sha256"])
        torch.testing.assert_close(actual[:4], expected[:4], rtol=0, atol=0)
        torch.testing.assert_close(actual[-1], expected[-1], rtol=0, atol=0)
        for i, m in enumerate(self.layers):
            self.assertNotIn("forward", vars(m))
            self.assertTrue(torch.equal(gather(m.kv_cache, PAGES), refkv[i]))
            for src, dst in zip(before[i], m.kv_cache):
                self.assertTrue(torch.equal(src[[0, 9]], dst[[0, 9]]))
        with step.sampler():
            with self.assertRaisesRegex(RuntimeError, "final normalized"):
                self.model.compute_logits(actual[3:4])
            self.model.compute_logits(actual[-1:])
        step.finish()
        self.assertTrue(json.loads((self.folder / "worker.json").read_text())["committed"])
        self.assertNotIn("forward", vars(self.model))
        self.assertNotIn("compute_logits", vars(self.model))

    def test_reject_bad_pages_or_overlap(self):
        check_pages(self.metadata, self.layers, L)
        self.md.block_tables[0, 0] = 0
        with self.assertRaisesRegex(RuntimeError, "Missing"):
            check_pages(self.metadata, self.layers, L)
        self.md.block_tables[0, 0] = PAGES[0]
        self.md.slot_mapping[2] = 0
        with self.assertRaisesRegex(RuntimeError, "slot mapping"):
            check_pages(self.metadata, self.layers, L)
        self.md.block_tables[0, 1] = 6
        with self.assertRaisesRegex(RuntimeError, "aliased"):
            check_pages(self.metadata, self.layers, L)

    def test_no_partial_commit_on_peer_failure(self):
        step = self.step("C")
        before = [gather(m.kv_cache, PAGES) for m in self.layers]

        def interrupted(src, shape, payload=None):
            if src == 1:
                raise TimeoutError("H unavailable")

        with (
            patch.object(self.worker, "link", lambda *_: nullcontext(interrupted)),
            self.assertRaises(TimeoutError),
            step.model_step(),
        ):
            self.model(self.ids[8:], self.positions)
        with self.assertRaisesRegex(RuntimeError, "Incomplete"):
            commit(self.layers, SLOTS, [], PAGES, L)
        for m, old in zip(self.layers, before):
            self.assertTrue(torch.equal(gather(m.kv_cache, PAGES), old))
            self.assertNotIn("forward", vars(m))
        self.assertNotIn("forward", vars(self.model))
        self.assertFalse((self.folder / "worker.json").exists())

    def test_admission(self):
        req = NS(req_id="id", num_computed_tokens=8192, prompt_token_ids=list(range(12288)))
        arm = {"prompt_sha256": digest(req.prompt_token_ids)}
        out = NS(
            scheduled_new_reqs=[req],
            num_scheduled_tokens={"id": 4096},
            scheduled_spec_decode_tokens={},
            total_num_scheduled_tokens=4096,
        )
        select = self.worker.request_for_step
        self.assertIs(select(out, arm), req)
        req.prefill_token_ids = req.prompt_token_ids
        del req.prompt_token_ids
        self.assertIs(select(out, arm), req)
        req.prompt_token_ids = req.prefill_token_ids
        req.sampling_params = NS(prompt_logprobs=1)
        self.assertIsNone(select(out, arm))
        req.sampling_params = None
        req.prompt_token_ids[55] += 1
        self.assertIsNone(select(out, arm))
        req.prompt_token_ids[55] -= 1
        out.num_scheduled_tokens = {"id": 4088, "peer": 8}
        self.assertIsNone(select(out, arm))


if __name__ == "__main__":
    unittest.main()
