# SPDX-License-Identifier: Apache-2.0
"""Check G5.1 runner permutations, competing assignments and divergence boundaries."""

import unittest

from g51_steps import candidates, relation


class TestMixedSteps(unittest.TestCase):
    def setUp(self):
        def row(index):
            return dict(
                index=index, prompt_tokens=2, prompt_ids=[8, 9], output_ids=[10, 11, 12], chunks=[[1, 1], [2, 2]]
            )

        self.turns = dict(bg=[row(0), row(1)], append=dict(send_ns=2))
        self.worker = dict(decode_lengths=[4, 3], decode_ids=[11, 10], top1=[12, 11, 99], peers=["first", "second"])

    def test_only_global_matching_survives_runner_reordering(self):
        # Both slots fit stream 0, but slot 0 is the only option for stream 1.
        self.turns["bg"][1]["output_ids"][0] = 7
        self.assertEqual(candidates(self.worker, self.turns, 0), [dict(slot=1, position=1)])
        self.assertEqual(candidates(self.worker, self.turns, 1), [dict(slot=0, position=2)])
        # A merged chunk at send time permits this match. An earlier chunk excludes it.
        self.turns["bg"][0]["chunks"] = [[1, 2], [2, 1]]
        with self.assertRaisesRegex(ValueError, "No complete matching"):
            candidates(self.worker, self.turns, 0)

    def test_distinct_slots_can_have_the_same_relation(self):
        options = candidates(self.worker, self.turns, 0)
        self.assertEqual(options, [dict(slot=0, position=2), dict(slot=1, position=1)])
        self.assertEqual([relation(options, i) for i in range(4)], ["before", "ambiguous", "ambiguous", "after"])
        self.worker.update(decode_lengths=[4, 4], decode_ids=[11, 11], top1=[12, 12, 99])
        options = candidates(self.worker, self.turns, 1)
        self.assertEqual(options, [dict(slot=0, position=2), dict(slot=1, position=2)])
        self.assertEqual(relation(options, 2), "at")

    def test_prompt_boundary_and_invalid_indices(self):
        row = self.turns["bg"][0]
        row["chunks"] = [[2, 3]]
        self.worker.update(decode_lengths=[2, 3], decode_ids=[9, 10], top1=[10, 11, 99])
        self.assertEqual(candidates(self.worker, self.turns, 0), [dict(slot=0, position=0)])
        for stream in (-1, 2, False, "0"):
            with self.subTest(stream=stream), self.assertRaises(ValueError):
                candidates(self.worker, self.turns, stream)
        with self.assertRaises(ValueError):
            candidates(dict(self.worker, top1=[10, 11]), self.turns, 0)
        for options, first in (([], 1), ([dict(position=1)], -1), ([dict(position=-1)], 1)):
            with self.subTest(options=options, first=first), self.assertRaises(ValueError):
                relation(options, first)
