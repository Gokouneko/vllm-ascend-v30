# SPDX-License-Identifier: Apache-2.0
"""Exercise the live interception and split paths with a tiny, non-contiguous page pool."""

from __future__ import annotations

import importlib
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from copy import deepcopy
from queue import Queue
from types import MethodType
from unittest.mock import patch

import torch
from g1_split import helper_forward
from g11_replay import intercept
from g11_trace import LayerTrace
from test_g1_split import PAGES, SCALE, SLOTS, L, SplitFixture, Wire


def tiny_forward(model, input_ids, positions):
    x = torch.sin(input_ids[:, None].float() + torch.arange(8)).bfloat16()
    for layer in model.model.layers:
        attn = layer.self_attn
        x = attn.qkv_proj(x)
        q = (x.float() + positions[:, None] / 32).bfloat16()
        y = attn.o_proj(attn.attn(q, q[:, :4], x[:, 4:]))
        x = layer.mlp(x + (y[0] if isinstance(y, tuple) else y))
    return x


class ReplayFixture(SplitFixture):
    def setUp(self):
        super().setUp()
        self.npu = sys.modules["torch_npu"]
        self.replay = importlib.import_module("g11_worker")
        self.calls = []
        self.mask = torch.triu(torch.ones(4, 4, dtype=torch.int8), diagonal=1)
        self.npu.npu_fused_infer_attention_score = self.kernel
        for layer in self.model.model.layers:
            layer.self_attn.o_proj = torch.nn.Identity()
            layer.mlp = torch.nn.Identity()
        self.model.forward = MethodType(tiny_forward, self.model)
        self.helper = deepcopy(self.model)
        layer = self.layers[0]
        layer.impl.forward = self.backend
        layer.forward = lambda *args: layer.impl.forward(*args)

    def backend(self, q, k, v):
        layer = self.layers[0]
        layer.impl.do_kv_cache_update(layer, k.reshape(-1, 1, 4), v.reshape(-1, 1, 4), layer.kv_cache, SLOTS)
        # Pass Q, K, V positionally and pad the scheduler table beyond the active pages.
        table = torch.cat((PAGES, torch.zeros(3))).int()[None, :]
        result = self.npu.npu_fused_infer_attention_score(
            q.reshape(-1, 2, 4),
            *(pool.view(-1, 2, 4) for pool in layer.kv_cache),
            input_layout="TND",
            block_table=table,
            actual_seq_lengths=[8],
            actual_seq_lengths_kv=[16],
            block_size=2,
            num_heads=2,
            num_key_value_heads=1,
            scale=SCALE,
            sparse_mode=3,
            atten_mask=self.mask,
        )
        return result[0].reshape(-1, 8)

    def kernel(self, query, key, value, **kwargs):
        length = kwargs["actual_seq_lengths_kv"][0]
        pages = kwargs["block_table"][0, : length // 2].long()
        self.calls.append((len(query), length, len(key), kwargs["block_table"].shape[1]))
        k, v = [t[pages].reshape(-1, 4).float() for t in (key, value)]
        visible = length - len(query)
        rows = []
        for i, q in enumerate(query.float(), visible + 1):
            rows.append(torch.softmax(q @ k[:i].T * kwargs["scale"], -1) @ v[:i])
        return torch.stack(rows).bfloat16(), None

    def run_model(self, mode):
        step = self.step(mode, self.replay.G11Worker.append_cls)
        with step.model_step():
            hidden = self.model(input_ids=self.ids[8:], positions=self.positions)
        return hidden, step.record["layer0"]


class TestReplay(ReplayFixture):
    def test_real_matrix_and_native_result(self):
        expected, trace = self.run_model("B1")
        report = json.loads((self.folder / "replay.json").read_text())
        self.assertEqual(report["status"], "G11_MATCH")
        self.assertEqual(report["capture"]["logical_pages"], PAGES.tolist())
        full = (8, 16, 10, 11)
        self.assertEqual(
            self.calls,
            [
                full,
                full,
                (4, 12, 10, 11),
                (4, 16, 10, 11),
                (8, 16, 8, 8),
                (4, 12, 6, 6),
                (4, 16, 8, 8),
                full,
            ],
        )
        self.assertEqual(trace["H"]["attention"], report["capture"]["c2_sha256"]["H"])
        self.calls.clear()
        repeat, repeat_trace = self.run_model("B2")
        self.assertEqual(self.calls, [full])
        self.assertEqual(trace, repeat_trace)
        self.assertTrue(torch.equal(expected, repeat))

        # Inject a shape-specific change. Only the replay should see it.
        def changed(query, key, value, **kwargs):
            out, _ = self.kernel(query, key, value, **kwargs)
            if len(query) == 4:
                out[0, 0, 0] += 1
            return out, None

        self.npu.npu_fused_infer_attention_score = changed
        actual, _ = self.run_model("B1")
        report = json.loads((self.folder / "replay.json").read_text())
        self.assertEqual(report["findings"], {"D": "split_only", "H": "split_only"})
        self.assertTrue(torch.equal(expected, actual))
        self.assertIs(self.npu.npu_fused_infer_attention_score, changed)

    def test_actual_split_fingerprints(self):
        _, baseline = self.run_model("B1")
        peer_trace = LayerTrace("H", L)
        queues = [Queue(), Queue()]
        d, h = [Wire(rank, queues) for rank in (0, 1)]
        helper = self.helper

        def run_h():
            ids = h(0, (4,))
            with peer_trace.projections(helper):
                last, _ = helper_forward(helper, ids, self.positions[4:], h, L, observer=peer_trace)
            h(1, (1, 8), last)

        with ThreadPoolExecutor(max_workers=1) as pool, patch.object(self.worker, "link", lambda *_: nullcontext(d)):
            task = pool.submit(run_h)
            _, actual = self.run_model("C")
            task.result()
        self.assertEqual(baseline, {**actual, **peer_trace.records})

    def test_abort_restores_bindings(self):
        original = self.npu.npu_fused_infer_attention_score
        self.mask.fill_(0)
        with self.assertRaisesRegex(ValueError, "mask"):
            self.run_model("B1")
        self.assertIs(self.npu.npu_fused_infer_attention_score, original)
        self.assertEqual(self.layers[0].impl.forward, self.backend)
        self.assertFalse(self.model.model.layers[0].mlp._forward_hooks)
        self.assertFalse((self.folder / "replay.json").exists())
        impl = torch.nn.Identity()
        with self.assertRaisesRegex(ValueError, "got 0"), intercept(impl, self.npu, None):
            impl(torch.zeros(1))
        self.assertNotIn("forward", vars(impl))
