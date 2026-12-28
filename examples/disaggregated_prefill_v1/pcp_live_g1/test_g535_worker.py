# SPDX-License-Identifier: Apache-2.0
"""Exercise the 48-layer Qwen3-MoE attention layout with CPU tensors and mock collectives."""

import importlib
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from threading import Barrier
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import g5_plan
import torch
from test_g1_split import Attention
from test_g2_execution import cpu_mixed
from test_g2_layout import CFG
from test_g2_worker import WorkerFixture
from test_g5_execution import cpu_wires
from test_g531 import _parse
from test_g534_plan import FLAGS

MOE_CFG = replace(CFG, layers=48, dim=128, hidden=2048, kv_heads=4)


def gqa(q, kv, table, lengths, ends, scale, cfg):
    assert q.shape[1:] == (32, 128)
    expanded = tuple(x.repeat_interleave(8, dim=2) for x in kv)
    # Score one row at a time so the CPU oracle uses identical reduction shapes on all ranks.
    rows, start = [], 0
    for i, (length, end) in enumerate(zip(lengths, ends)):
        for row in range(start, end):
            visible = length - end + row + 1
            rows.append(cpu_mixed(q[row : row + 1], expanded, table[i : i + 1], [visible], [1], scale, cfg))
        start = end
    return torch.cat(rows)


class Qwen3MoeForCausalLM(torch.nn.Module):
    """Synthetic projections with real GQA and hidden widths. No checkpoint or expert kernels."""

    def __init__(self):
        super().__init__()
        self.config = NS(num_experts=128, num_experts_per_tok=8, moe_intermediate_size=768, hidden_size=2048)
        self.model = NS(layers=[])
        for i in range(48):
            layer = Attention(i)
            layer.kv_cache = torch.randn(2, 12, 2, 4, 128, dtype=torch.bfloat16)
            attention = NS(
                num_heads=32,
                num_kv_heads=4,
                head_dim=128,
                q_size=4096,
                kv_size=512,
                attn=layer,
                qkv_proj=torch.nn.Identity(),
            )
            self.model.layers.append(NS(self_attn=attention, mlp=NS(experts=object())))

    def forward(self, input_ids, positions):
        x = torch.sin(input_ids[:, None].float() + torch.arange(2048)).bfloat16()
        for block in self.model.layers:
            a = block.self_attn
            hidden = a.qkv_proj(x)
            q = torch.cat((hidden, hidden), dim=1)
            out = a.attn(q, hidden[:, :512], hidden[:, 512:1024])
            x = x + out[:, :2048] * 0.01
        return x

    def compute_logits(self, hidden_states):
        return hidden_states.float()


class TestG535Worker(WorkerFixture):
    def setUp(self):
        super().setUp()
        self.g5 = importlib.import_module("g5_worker")
        self.moe = Qwen3MoeForCausalLM()
        self.config = NS(parallel_config=NS(enable_expert_parallel=False))

    def test_select(self):
        root = self.folder.parent
        with patch.object(sys, "path", sys.path[:]):
            spec = vars(_parse(self.folder, *FLAGS, "--g535-moe", "--smoke"))
        g5_plan.save(root / "plan.json", spec)
        workers = {d: self.g5.G5Worker() for d in spec["devices"]}
        for trial in g5_plan.trials(spec):
            g5_plan.save(root / "current.json", dict(index=trial["index"]))
            for device, worker in workers.items():
                with (
                    patch.object(Path, "cwd", return_value=root / f"d{device}"),
                    patch.dict(os.environ, ASCEND_RT_VISIBLE_DEVICES=str(device)),
                ):
                    if worker._select():
                        cfg = worker._cfg
                        self.assertEqual((cfg.layers, cfg.hidden, cfg.shape(1024)), (48, 2048, (2, 1024, 4, 128)))
                        worker._g2_done = True

    def test_replica_guard(self):
        check = self.g5._check_moe_replica
        check(self.moe, self.config)
        with self.assertRaises(ValueError):
            check(self.model, self.config)
        with patch.object(self.config.parallel_config, "enable_expert_parallel", True), self.assertRaises(ValueError):
            check(self.moe, self.config)
        block = self.moe.model.layers[-1]
        for module, name in (
            (block.self_attn, "num_kv_heads"),
            (block.mlp, "experts"),
            (self.moe.config, "num_experts"),
        ):
            with self.subTest(name=name), patch.object(module, name, None), self.assertRaises(ValueError):
                check(self.moe, self.config)
        req = self.output.scheduled_new_reqs[0]
        with self.assertRaisesRegex(RuntimeError, "Qwen3ForCausalLM"):
            self.g5.ReadbackControl(self.folder, self.moe, self.armed, req, {}, MOE_CFG)
        with self.assertRaisesRegex(RuntimeError, "Qwen3MoeForCausalLM"):
            self.g5._MoeAppend(self.folder, self.model, self.armed, req, {}, CFG)

    def test_local_context_abort(self):
        original = dict(num_tokens=10, padded_num_tokens=10, max_tokens_across_dp=10, mc2_mask=torch.ones(10))
        ctx = NS(additional_kwargs=original, attn_metadata=self.metadata)
        step = self.g5._MoeGroupForward(self.layout, None, MOE_CFG, 4)
        layers = self.g5.attention_layers(self.moe, MOE_CFG)
        with (
            patch.object(self.g5, "get_forward_context", return_value=ctx),
            self.assertRaisesRegex(RuntimeError, "abort"),
            step.installed(layers),
        ):
            for key in ("num_tokens", "padded_num_tokens", "max_tokens_across_dp"):
                self.assertEqual(ctx.additional_kwargs[key], 4)
            self.assertEqual(len(ctx.additional_kwargs["mc2_mask"]), 4)
            self.assertIs(ctx.attn_metadata, self.metadata)
            raise RuntimeError("abort")
        self.assertIs(ctx.additional_kwargs, original)
        self.assertTrue(all("forward" not in vars(layer) for layer in layers))

    def test_packed_prefix_and_gather(self):
        cfg = MOE_CFG
        layers = self.g5.attention_layers(self.moe, cfg)
        pools = [layer.kv_cache.clone() for layer in layers]
        expected = torch.sin(self.ids[:, None].float() + torch.arange(2048)).bfloat16()
        for layer, pool in zip(layers, pools):
            q = torch.cat((expected, expected), dim=1).view(-1, 32, 128)
            pool.flatten(1, 2)[:, self.layout.slots.long()] = expected[:, :1024].view(-1, 2, 4, 128).transpose(0, 1)
            out = gqa(q, pool, self.layout.table, self.layout.lengths, [1, 2, 10], layer.impl.scale, cfg)
            expected = expected + out[:, :2048] * 0.01

        route = g5_plan.groups.FixedGroups(range(8), {8: 4}, cfg.block).route(7, 8)
        wires = cpu_wires(route, cfg)
        for device, wire in zip(route.order, wires):
            comm = wire.warm.comm.comm
            comm.rank, comm.world_size = route.members.index(device), 4
        inputs = [None] * 4
        barrier = Barrier(4, timeout=5)

        def bind(comm):
            def gather(send, recv, stream):
                inputs[comm.rank] = send
                barrier.wait()
                torch.stack(inputs, out=recv)
                barrier.wait()

            return gather

        def helper(rank, model):
            wire = wires[rank]
            prefixes, _ = wire.warm_helper(prefix_method="packed")
            wire.configure_hot("gather", audit=True)
            return self.g5.execution.helper_forward(model, wire.hot, cfg, 4, rank, prefixes, lambda _: None)

        def fia(query, key, value, **kwargs):
            self.assertEqual((kwargs["num_heads"], kwargs["num_key_value_heads"]), (32, 4))
            kv = tuple(x.view(-1, cfg.block, 4, 128) for x in (key, value))
            out = gqa(
                query,
                kv,
                kwargs["block_table"],
                kwargs["actual_seq_lengths_kv"],
                kwargs["actual_seq_lengths"],
                kwargs["scale"],
                cfg,
            )
            return out, None

        original = dict(num_tokens=10)
        ctx = NS(additional_kwargs=original, attn_metadata={layer.layer_name: self.md for layer in layers})
        with (
            patch.object(self.g5, "get_forward_context", return_value=ctx),
            patch.object(self.mod, "get_forward_context", return_value=ctx),
            patch.object(sys.modules["torch_npu"], "npu_fused_infer_attention_score", fia),
            patch.object(torch, "npu", NS(current_stream=lambda: Mock()), create=True),
            patch("g517_link._bind", bind),
            ThreadPoolExecutor(max_workers=3) as pool,
        ):
            futures = [pool.submit(helper, rank, deepcopy(self.moe)) for rank in range(1, 4)]
            wires[0].warm_owner(layers, self.layout.pages[:4], prefix_method="packed")
            wires[0].configure_hot("gather", audit=True)
            req, peers = self.mod.admit(self.output, self.armed, cfg)
            step = self.g5._MoeAppend(self.folder, self.moe, self.armed, req, {}, cfg)
            step.prepare(peers, self.layout.pages[:4], wires[0].hot)
            step.record.update(width=4, shard=2, g512=dict(check="batched"))
            with step.model_step(), step.sampler():
                actual = self.moe(self.ids, self.positions)
                self.moe.compute_logits(actual[[0, 1, -1]])
            step.check_commit()
            for future in futures:
                self.assertEqual(future.result()[1], [2] * 48)
        for wire in wires:
            wire.finish()
        self.assertIs(ctx.additional_kwargs, original)
        self.assertTrue(step.sampled and step.record["kv_checked"])
        self.assertEqual(step.record["counts"], [4] * 48)
        self.assertTrue(torch.equal(actual[[0, 1, -1]], expected[[0, 1, -1]]))
        for layer, pool in zip(layers, pools):
            self.assertTrue(torch.equal(layer.kv_cache, pool))
