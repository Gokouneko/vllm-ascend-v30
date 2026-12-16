# SPDX-License-Identifier: Apache-2.0
"""Run the H rehearsal with the CPU Qwen fixture and check the exact inputs to each FIA."""

from __future__ import annotations

import sys
import unittest
from contextlib import ExitStack, nullcontext
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import torch
from g21_rehearsal import rehearse
from test_g1_split import L, Qwen3ForCausalLM, cpu_fia


class TestRehearsal(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        self.model = Qwen3ForCausalLM()
        self.worker = NS(vllm_config=NS())
        self.prefixes = [torch.randn(L.shape(L.prefix), dtype=torch.bfloat16) for _ in range(L.layers)]
        self.layers = [layer.self_attn.attn for layer in self.model.model.layers]
        self.fia = Mock(side_effect=cpu_fia)
        self.rope = Mock()
        self.forward_context = Mock(return_value=nullcontext())
        self.config = Mock(return_value=nullcontext())
        modules = {
            "torch_npu": NS(npu_fused_infer_attention_score=self.fia),
            "vllm.config": NS(set_current_vllm_config=self.config),
            "vllm.forward_context": NS(set_forward_context=self.forward_context),
            "vllm_ascend.ops.rotary_embedding": NS(update_cos_sin=self.rope),
            "vllm_ascend.attention.attention_mask": NS(
                AttentionMaskBuilder=lambda dev: NS(get_splitfuse_attn_mask=lambda: None)
            ),
        }
        stack.enter_context(patch.dict(sys.modules, modules))
        for target in ("g2_transport.link", "g1_link.Transfer.__call__", "torch.distributed.broadcast"):
            stack.enter_context(patch(target, side_effect=AssertionError("Unexpected communication")))

    def test_real_helper_forward_keeps_original_history(self):
        prefixes = [p.clone() for p in self.prefixes]
        caches = [[p.clone() for p in layer.kv_cache] for layer in self.layers]
        with patch.object(self.model, "forward", wraps=self.model.forward) as forward:
            stats = rehearse(self.worker, self.model, self.prefixes, L)
        self.assertEqual(set(stats), {"rehearsal_ms", "rehearsal_counts"})
        self.assertEqual(stats["rehearsal_counts"], [L.half] * L.layers)
        self.assertGreater(stats["rehearsal_ms"], 0)
        self.config.assert_called_once_with(self.worker.vllm_config)
        self.forward_context.assert_called_once_with(None, self.worker.vllm_config, num_tokens=L.half)
        forward.assert_called_once()
        ids = forward.call_args.kwargs["input_ids"]
        positions = forward.call_args.kwargs["positions"]
        self.assertEqual(ids.dtype, torch.int64)
        self.assertEqual(ids.tolist(), [1000] * L.half)
        self.assertEqual(positions.tolist(), list(range(L.middle, L.end)))
        self.rope.assert_called_once_with(positions)
        self.assertEqual(self.fia.call_count, L.layers)
        for i, call in enumerate(self.fia.call_args_list):
            self.assertEqual(call.kwargs["actual_seq_lengths_kv"], [L.end])
            kv = torch.stack([call.kwargs[k] for k in ("key", "value")]).reshape(L.shape(L.end))
            self.assertTrue(torch.equal(kv[:, : L.prefix], prefixes[i]))
            self.assertFalse(kv[:, L.prefix : L.middle].any())
            self.assertTrue(kv[:, L.middle :].any())
            self.assertTrue(torch.equal(self.prefixes[i], prefixes[i]))
            self.assertNotIn("forward", vars(self.layers[i]))
            for actual, before in zip(self.layers[i].kv_cache, caches[i]):
                self.assertTrue(torch.equal(actual, before))

    def test_failure_restores_attention(self):
        self.fia.side_effect = RuntimeError("FIA failed")
        with self.assertRaisesRegex(RuntimeError, "FIA failed"):
            rehearse(self.worker, self.model, self.prefixes, L)
        self.assertTrue(all("forward" not in vars(layer) for layer in self.layers))

    def test_reject_bad_prefix_and_nonfinite_output(self):
        with self.assertRaisesRegex(ValueError, "Missing rehearsal"):
            rehearse(self.worker, self.model, self.prefixes[:-1], L)
        self.fia.assert_not_called()
        self.fia.side_effect = lambda **kw: (torch.full_like(kw["query"], float("nan")), None)
        with self.assertRaisesRegex(ValueError, "Nonfinite"):
            rehearse(self.worker, self.model, self.prefixes, L)
