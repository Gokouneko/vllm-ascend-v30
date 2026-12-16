# SPDX-License-Identifier: Apache-2.0
"""CPU mixed forward against independent attention over every logical query row."""

from __future__ import annotations

import sys
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from queue import Queue
from types import SimpleNamespace as NS
from unittest.mock import patch

import torch
from g1_split import gather, helper_forward
from g2_bootstrap import engine
from g2_transport import WarmHistory, warm_owner
from test_g1_split import SCALE, Qwen3ForCausalLM, Wire, cpu_fia
from test_g2_layout import CFG, MixedLayoutFixture

EXEC = engine("execution")


def cpu_mixed(q, kv, table, lengths, q_ends, scale, cfg):
    """Interpret TND query boundaries and the right-aligned causal mask."""
    outputs, start = [], 0
    for i, (n, end) in enumerate(zip(lengths, q_ends)):
        pages = table[i, : (n + cfg.block - 1) // cfg.block].long()
        k, v = gather(kv, pages)[:, :n].float().transpose(1, 2)
        mask = torch.arange(n)[None, :] <= torch.arange(n - (end - start), n)[:, None]
        out = torch.nn.functional.scaled_dot_product_attention(
            q[start:end].float().transpose(0, 1), k, v, attn_mask=mask, scale=scale
        )
        outputs.append(out.transpose(0, 1).flatten(1))
        start = end
    return torch.cat(outputs).bfloat16()


class MixedModelFixture(MixedLayoutFixture):
    def setUp(self):
        super().setUp()
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        torch.manual_seed(1234)
        self.model = Qwen3ForCausalLM()
        self.model.model.layers = self.model.model.layers[: CFG.layers]
        for spec, block in zip(self.layers, self.model.model.layers):
            block.self_attn.attn.layer_name = spec.layer_name
            block.self_attn.attn.kv_cache = torch.randn_like(spec.kv_cache)
        self.layers = [block.self_attn.attn for block in self.model.model.layers]
        self.layout = self.mixed()

    def oracle(self, pools):
        # Tiny Qwen3 fixture, with full K/V written before evaluating each query's exact visible interval.
        x = torch.sin(self.ids[:, None].float() + torch.arange(CFG.hidden)).bfloat16()
        for pool in pools:
            q = (x.float() + self.positions[:, None] / 32).bfloat16()
            pool.flatten(1, 2)[:, self.md.slot_mapping.long()] = torch.stack((q[:, :4], x[:, 4:])).unsqueeze(2)
            rows = []
            for i, pos in enumerate(self.positions.tolist()):
                pages = self.md.block_tables[min(2, i), : pos // CFG.block + 1].long()
                k, v = pool[:, pages].reshape(2, -1, 4)[:, : pos + 1].float()
                weights = torch.softmax(q[i].float().reshape(2, 4) @ k.T * SCALE, dim=-1)
                rows.append((weights @ v).flatten())
            x = x + torch.stack(rows).bfloat16()
        return torch.nn.functional.normalize(x.float(), dim=-1).bfloat16()


class MixedForwardTest(MixedModelFixture):
    def test_warm_helper_and_mixed_queries(self):
        pools = [layer.kv_cache.clone() for layer in self.layers]
        expected = self.oracle(pools)
        peer = deepcopy(self.model)
        queues = [Queue(), Queue()]
        d, h = (Wire(rank, queues) for rank in (0, 1))
        step = EXEC.MixedForward(self.layout, d, CFG, attention=cpu_mixed)

        def helper():
            prefixes = [h(0, CFG.shape(CFG.prefix)) for _ in range(CFG.layers)]
            h(1, (1,), torch.ones(1, dtype=torch.long))
            ids = h(0, (CFG.half,))
            last, _ = helper_forward(peer, ids, self.positions[-CFG.half :], WarmHistory(h, prefixes, CFG), CFG)
            h(1, (1, CFG.hidden), last)

        modules = {
            "torch_npu": NS(npu_fused_infer_attention_score=cpu_fia),
            "vllm_ascend.attention.attention_mask": NS(
                AttentionMaskBuilder=lambda dev: NS(get_splitfuse_attn_mask=lambda: None)
            ),
        }
        with ThreadPoolExecutor(max_workers=1) as executor, patch.dict(sys.modules, modules):
            future = executor.submit(helper)
            warm_owner(d, self.layers, self.layout.pages[: CFG.prefix // CFG.block], CFG)
            actual = step.run(self.layers, self.model, self.ids, self.positions, (), {}, lambda _: None)
            future.result()
        self.assertTrue(torch.equal(expected[:6], actual[:6]))
        self.assertTrue(torch.equal(expected[-1], actual[-1]))
        self.assertFalse(actual[6:-1].any())
        for layer, pool in zip(self.layers, pools):
            self.assertTrue(torch.equal(layer.kv_cache, pool))
            self.assertNotIn("forward", vars(layer))
        EXEC.verify_append(self.layers, self.layout.pages, step.written, CFG)
        with self.assertRaisesRegex(RuntimeError, "Missing K or V"):
            EXEC.verify_append(self.layers, self.layout.pages, [step.written[0][:1], step.written[1]], CFG)
        self.layers[1].kv_cache[1, 10, 1, 0, 1] += 1
        with self.assertRaisesRegex(RuntimeError, "readback"):
            EXEC.verify_append(self.layers, self.layout.pages, step.written, CFG)

    def test_abort_restores_methods_and_rotary_positions(self):
        rotations = []
        prior = self.layers[0].forward
        self.layers[0].forward = prior

        def fail(*args):
            raise RuntimeError("forward aborted")

        step = EXEC.MixedForward(self.layout, lambda *args: None, CFG)
        with self.assertRaisesRegex(RuntimeError, "forward aborted"):
            step.run(self.layers, fail, self.ids, self.positions, (), {}, rotations.append)
        self.assertIs(self.layers[0].forward, prior)
        self.assertNotIn("forward", vars(self.layers[1]))
        self.assertEqual([t.tolist() for t in rotations], [self.positions[:6].tolist(), self.positions.tolist()])
