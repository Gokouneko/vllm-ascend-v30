# SPDX-License-Identifier: Apache-2.0
"""Check the optional G5.30 helper timing hook against an unsplit CPU forward."""

import torch
from g1_split import gather
from test_g2_execution import MixedModelFixture, cpu_mixed
from test_g2_layout import CFG
from test_g5_execution import GROUP


class TestG530Execution(MixedModelFixture):
    def exercise(self, rank, retain):
        width = 4
        shard = 2 * CFG.half // width
        start = rank * shard
        visible = CFG.prefix + start + shard
        pools = [layer.kv_cache.clone() for layer in self.layers]
        expected = self.oracle(pools)
        histories = [gather(pool, self.layout.pages) for pool in pools]
        tokens = self.ids[2:].long()
        events = []

        def exchange(index, source, payload):
            events.append("exchange")
            parts = histories[index][:, CFG.prefix :].split(shard, dim=1)
            self.assertEqual(source, rank)
            self.assertTrue(torch.equal(payload, parts[rank]))
            return parts

        def transfer(src, shape, payload=None):
            if src == 0:
                events.append("ids")
                return tokens
            events.append("hidden")
            self.assertEqual(src, width - 1)
            if rank == src:
                self.assertTrue(torch.equal(payload, expected[-1:]))
            else:
                self.assertIsNone(payload)
            return expected[-1:]

        transfer.exchange_layer = exchange

        def rotary(positions):
            events.append("rotary")
            self.assertEqual(positions.tolist(), list(range(CFG.prefix + start, visible)))

        def attention(q, kv, table, lengths, ends, scale, cfg):
            events.append("attention")
            self.assertEqual(lengths, [visible])
            self.assertTrue(all(len(x) * CFG.block == visible for x in kv))
            return cpu_mixed(q, kv, table, lengths, ends, scale, cfg)

        def hook(step):
            events.append("hook")
            self.assertEqual((step.rank, step.retain), (rank, retain))

            def wrap(name, fn):
                def call(*args, **kwargs):
                    events.append(name)
                    return fn(*args, **kwargs)

                return call

            step._cache = wrap("cache", step._cache)
            step.attention = wrap("wrapped", step.attention)

        # Repeat the original call after instrumentation to detect leaked wrappers.
        for options in ({}, {"step_hook": hook}, {}):
            prefixes = [x[:, : CFG.prefix].clone() for x in histories]
            events.clear()
            ids, counts = GROUP.helper_forward(
                self.model,
                transfer,
                CFG,
                width,
                rank,
                prefixes,
                rotary,
                attention=attention,
                retain=retain,
                **options,
            )
            per_layer = ["exchange", "cache", "wrapped", "attention"] if options else ["exchange", "attention"]
            begin = ["hook"] if options else []
            self.assertEqual(events, begin + ["ids", "rotary"] + per_layer * CFG.layers + ["hidden"])
            self.assertTrue(torch.equal(ids, tokens[start : start + shard]))
            self.assertEqual(counts, [shard] * CFG.layers)
            for prefix, history in zip(prefixes, histories):
                self.assertTrue(torch.equal(prefix, history if retain else history[:, : CFG.prefix]))

    def test_single_step_last_rank(self):
        self.exercise(rank=3, retain=False)

    def test_intermediate_step_keeps_later_shards_out_of_attention(self):
        self.exercise(rank=1, retain=True)
