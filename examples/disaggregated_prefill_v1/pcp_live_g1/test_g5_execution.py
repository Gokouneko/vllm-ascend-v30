# SPDX-License-Identifier: Apache-2.0
"""Exercise every shard of a mixed append against an independent unsplit CPU oracle."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from dataclasses import replace
from queue import Queue
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch
from g1_split import gather
from g2_bootstrap import engine
from g5_link import _GroupWire, _LogicalComm
from test_g2_execution import EXEC, MixedModelFixture, cpu_mixed
from test_g2_layout import CFG, LAYOUT

GROUP = engine("group_execution")


def extend_mixed(fixture, half):
    """Grow the append in the mixed fixture while preserving the shared prefix and both decode slots."""
    cfg = replace(CFG, half=half)
    extra = 2 * (half - CFG.half) // cfg.block
    for layer in fixture.layers:
        pool = layer.kv_cache
        first = pool.shape[1]
        layer.kv_cache = torch.cat((pool, pool.new_zeros((2, extra, *pool.shape[2:]))), dim=1)
    md = fixture.md
    pages = torch.arange(first + extra - 1, first - 1, -1, dtype=md.block_tables.dtype)
    table = md.block_tables[:, : CFG.end // cfg.block]
    md.block_tables = torch.cat([table, table.new_zeros((len(table), extra))], dim=1)
    md.block_tables[-1, -extra:] = pages
    md.num_actual_tokens = 2 + 2 * cfg.half
    md.actual_seq_lengths_q[-1] = md.num_actual_tokens
    md.seq_lens_list[-1] = cfg.end
    slots = (pages[:, None] * cfg.block + torch.arange(cfg.block, dtype=pages.dtype)).flatten()
    md.slot_mapping = torch.cat([md.slot_mapping, slots])
    fixture.ids = torch.arange(md.num_actual_tokens, dtype=torch.int32)
    fixture.positions = torch.tensor([4, 3, *range(cfg.prefix, cfg.end)])
    fixture.layout = LAYOUT.check_mixed(
        fixture.metadata, fixture.layers, fixture.ids, fixture.positions, fixture.ids[2:], 2, cfg
    )
    return cfg


def cpu_wires(route, cfg):
    """Use the production wire and rank translation. Only physical HCCL is a CPU queue."""
    queues = [[Queue() for _ in route.members] for _ in route.members]

    def wire(device):
        physical = route.members.index(device)

        def broadcast(tensor, src, stream):
            if src == physical:
                for peer, queue in enumerate(queues[src]):
                    if peer != src:
                        queue.put(tensor.clone())
            else:
                tensor.copy_(queues[src][physical].get(timeout=5))

        comm = SimpleNamespace(device=torch.device("cpu"), broadcast=broadcast)
        return _GroupWire(_LogicalComm(comm, route, device), cfg, route.width)

    return [wire(device) for device in route.order]


class GroupForwardTest(MixedModelFixture):
    def setUp(self):
        super().setUp()
        cfg = self.cfg = extend_mixed(self, half=8)
        self.prefixes = [gather(layer.kv_cache, self.layout.pages[: cfg.prefix // cfg.block]) for layer in self.layers]

    def run_group(self, width):
        cfg = self.cfg
        shard = 2 * cfg.half // width
        pools = [layer.kv_cache.clone() for layer in self.layers]
        expected = self.oracle(pools)
        route = engine("groups").FixedGroups(range(8), {2 * cfg.half: width}, cfg.block).route(7, 2 * cfg.half)
        wires = cpu_wires(route, cfg)
        original = [layer.kv_cache.clone() for layer in self.layers]
        models = [self.model] + [deepcopy(self.model) for _ in range(width - 1)]
        rotations = [[] for _ in range(width)]
        hashes = [None] * width

        def helper(rank):
            def attention(q, kv, table, lengths, ends, scale, config):
                # A helper receives later shards for collective ordering only.
                visible = cfg.prefix + (rank + 1) * shard
                self.assertEqual((lengths, ends), ([visible], [shard]))
                self.assertEqual(len(kv[0]) * cfg.block, visible)
                self.assertEqual(table.tolist(), [list(range(visible // cfg.block))])
                return cpu_mixed(q, kv, table, lengths, ends, scale, config)

            prefixes, hashes[rank] = wires[rank].warm_helper()
            return GROUP.helper_forward(
                models[rank],
                wires[rank].hot,
                cfg,
                width,
                rank,
                prefixes,
                rotations[rank].append,
                attention=attention,
            )

        npu = SimpleNamespace(current_stream=lambda: SimpleNamespace(synchronize=lambda: None))
        with patch.object(torch, "npu", npu, create=True), ThreadPoolExecutor(max_workers=width - 1) as executor:
            futures = [executor.submit(helper, rank) for rank in range(1, width)]
            hashes[0] = wires[0].warm_owner(self.layers, self.layout.pages[: cfg.prefix // cfg.block])
            step = GROUP.GroupForward(self.layout, wires[0].hot, cfg, width, attention=cpu_mixed)
            actual = step.run(self.layers, self.model, self.ids, self.positions, (), {}, rotations[0].append)
            for rank, future in enumerate(futures, 1):
                ids, counts = future.result()
                start = 2 + rank * shard
                self.assertEqual(counts, [shard] * cfg.layers)
                self.assertEqual(ids.tolist(), self.ids[start : start + shard].tolist())
                self.assertEqual(
                    [x.tolist() for x in rotations[rank]], [self.positions[start : start + shard].tolist()]
                )
        self.assertEqual(len(set(hashes)), 1)
        for channel in wires:
            channel.finish()
            self.assertEqual(channel.hot.calls, 2 + width * cfg.layers)
        self.assertEqual(step.counts, [2 + shard] * cfg.layers)
        self.assertEqual(step.lengths, [5, 4, cfg.prefix + shard])
        self.assertEqual(step.q_ends, [1, 2, 2 + shard])
        self.assertEqual(
            [x.tolist() for x in rotations[0]], [self.positions[: 2 + shard].tolist(), self.positions.tolist()]
        )
        self.assertEqual(actual.shape, expected.shape)
        self.assertTrue(torch.equal(actual[: 2 + shard], expected[: 2 + shard]))
        self.assertFalse(actual[2 + shard : -1].any())
        self.assertTrue(torch.equal(actual[-1:], expected[-1:]))
        self.assertTrue(torch.equal(step.completion, expected[-1:]))
        EXEC.verify_append(self.layers, self.layout.pages, step.written, cfg)
        for layer, pool in zip(self.layers, pools):
            self.assertTrue(torch.equal(layer.kv_cache, pool))
        for rank, model in enumerate(models):
            for block, pool in zip(model.model.layers, original):
                self.assertNotIn("forward", vars(block.self_attn.attn))
                if rank:
                    self.assertTrue(torch.equal(block.self_attn.attn.kv_cache, pool))

    def test_two_ranks(self):
        self.run_group(2)

    def test_four_ranks(self):
        self.run_group(4)

    def test_eight_ranks(self):
        self.run_group(8)

    def test_invalid_geometry_and_helper_rejected_before_communication(self):
        transfer = Mock()
        for width, cfg in (
            (1, self.cfg),
            (3, self.cfg),
            (8, CFG),
            (2, replace(CFG, prefix=7)),
            (4, replace(CFG, half=5)),
        ):
            with self.subTest(width=width, cfg=cfg), self.assertRaises(ValueError):
                GROUP.GroupForward(self.layout, transfer, cfg, width)
        for rank, prefixes in ((0, self.prefixes), (4, self.prefixes), (1, self.prefixes[:1])):
            with self.subTest(rank=rank), self.assertRaises(ValueError):
                GROUP.helper_forward(self.model, transfer, self.cfg, 4, rank, prefixes, Mock())
        transfer.assert_not_called()

    def test_abort_restores_hooks_and_owner_rotary_positions(self):
        prior = self.layers[0].forward
        self.layers[0].forward = prior
        rotations = []

        def fail(src, shape, payload=None):
            if shape == (2 * self.cfg.half,):
                return self.ids[2:].long()
            raise RuntimeError("interrupted KV broadcast")

        step = GROUP.GroupForward(self.layout, fail, self.cfg, 4)
        with self.assertRaisesRegex(RuntimeError, "interrupted KV broadcast"):
            step.run(self.layers, self.model, self.ids, self.positions, (), {}, rotations.append)
        self.assertEqual([x.tolist() for x in rotations], [self.positions[:6].tolist(), self.positions.tolist()])
        self.assertIsNone(step.completion)
        self.assertIs(self.layers[0].forward, prior)
        self.assertNotIn("forward", vars(self.layers[1]))
        with self.assertRaisesRegex(RuntimeError, "interrupted KV broadcast"):
            GROUP.helper_forward(self.model, fail, self.cfg, 4, 2, self.prefixes, Mock())
        self.assertIs(self.layers[0].forward, prior)
        self.assertNotIn("forward", vars(self.layers[1]))
