# SPDX-License-Identifier: Apache-2.0
"""Execute the decoder against a CPU helper replay built from full causal attention."""

from __future__ import annotations

from dataclasses import replace

import torch
from g1_split import G1, gather
from test_g2_execution import EXEC, MixedModelFixture, cpu_mixed
from test_g2_layout import CFG


class TestPairedExecution(MixedModelFixture):
    def _run(self, paired, bad_completion=None):
        pools = [layer.kv_cache.clone() for layer in self.layers]
        expected = self.oracle(pools)
        # Two background rows, followed by eight append rows. H runs logical rows 4..7 or 6..9.
        start, end = (4, 8) if paired else (6, 10)
        owner = [0, 1, 2, 3, 8, 9] if paired else [0, 1, 2, 3, 4, 5]
        messages = [(0, self.ids[start:end].long())]
        for pool in pools:
            append = gather(pool, self.layout.pages)[:, CFG.prefix :]
            local = append[:, [0, 1, 6, 7]] if paired else append[:, :4]
            remote = append[:, 2:6] if paired else append[:, 4:]
            messages.extend(((0, local), (1, remote)))
        completion = expected[end - 1 : end]
        messages.append((1, completion))

        def replay(src, shape, payload=None):
            rank, value = messages.pop(0)
            self.assertEqual((src, shape), (rank, value.shape))
            if src == 0:
                self.assertEqual(payload.dtype, value.dtype)
                self.assertTrue(torch.equal(payload, value))
                return payload
            self.assertIsNone(payload)
            if not messages and bad_completion is not None:
                return bad_completion
            return value

        rotations = []
        step = EXEC.MixedForward(self.layout, replay, CFG, attention=cpu_mixed, paired=paired)
        actual = step.run(self.layers, self.model, self.ids, self.positions, (), {}, rotations.append)
        self.assertFalse(messages)
        self.assertEqual([x.tolist() for x in rotations], [self.positions[owner].tolist(), self.positions.tolist()])
        self.assertTrue(torch.equal(actual[owner], expected[owner]))
        self.assertTrue(torch.equal(actual[[0, 1, -1]], expected[[0, 1, -1]]))
        self.assertFalse(actual[start : end if paired else end - 1].any())
        self.assertIs(step.completion, completion)
        if paired:
            self.assertFalse(torch.equal(actual[-1:], completion))
        for layer, pool in zip(self.layers, pools):
            self.assertTrue(torch.equal(layer.kv_cache, pool))
            self.assertNotIn("forward", vars(layer))
        EXEC.verify_append(self.layers, self.layout.pages, step.written, CFG)

    def test_first_and_last_quarters(self):
        self._run(True)

    def test_contiguous_halves(self):
        self._run(False)

    def test_completion_contract_even_when_owner_samples_locally(self):
        with self.assertRaisesRegex(RuntimeError, "hidden states"):
            self._run(True, torch.empty(2, CFG.hidden, dtype=torch.bfloat16))

    def test_query_boundaries_for_4096_tokens(self):
        layout = replace(self.layout, lengths=[5, 4, G1.end])
        step = EXEC.MixedForward(layout, None, G1, paired=True)
        self.assertEqual(step.q_ends, [1, 2, 1026, 2050])
        self.assertEqual(step.lengths, [5, 4, 9216, 12288])
        self.assertTrue(torch.equal(step.table, layout.table[[0, 1, 2, 2]]))
        self.assertEqual(layout.lengths, [5, 4, 12288])
        with self.assertRaisesRegex(ValueError, "block-aligned"):
            EXEC.MixedForward(self.layout, None, replace(CFG, half=CFG.block), paired=True)
