# SPDX-License-Identifier: Apache-2.0
"""CPU-only checks of fixed append-PCP groups and request ownership."""

from __future__ import annotations

import unittest
from dataclasses import FrozenInstanceError

from g2_bootstrap import engine

groups = engine("groups")


class TestG5Groups(unittest.TestCase):
    def setUp(self):
        self.plan = groups.FixedGroups(list(range(8)), groups.parse_rules("2048:2,4096:4"))

    def test_fixed_partitions_and_all_owners(self):
        for tokens, expected in (
            (2048, ((0, 1), (2, 3), (4, 5), (6, 7))),
            (4096, ((0, 1, 2, 3), (4, 5, 6, 7))),
        ):
            width = len(expected[0])
            self.assertEqual(self.plan.groups(width), expected)
            for members in expected:
                for index, owner in enumerate(members):
                    with self.subTest(tokens=tokens, owner=owner):
                        route = self.plan.route(owner, tokens)
                        self.assertEqual((route.owner, route.tokens, route.width), (owner, tokens, width))
                        self.assertEqual(route.members, members)
                        self.assertEqual(route.order, members[index:] + members[:index])
                        self.assertEqual(route.rank(owner), 0)
                        self.assertEqual([route.rank(d) for d in route.order], list(range(width)))
                        self.assertEqual(route.shard, 1024)

    def test_nonmonotonic_physical_ids_and_custom_table(self):
        devices = [17, 10, 14, 13, 19, 15, 18, 16]
        plan = groups.FixedGroups(devices, {64: 1, 256: 4, 512: 8}, block=64)
        self.assertEqual(plan.devices, tuple(devices))
        self.assertEqual(plan.route(15, 256).members, (19, 15, 18, 16))
        self.assertEqual(plan.route(15, 256).order, (15, 18, 16, 19))
        self.assertEqual(plan.route(14, 512).order, (14, 13, 19, 15, 18, 16, 17, 10))
        self.assertEqual(plan.route(16, 64).order, (16,))
        self.assertEqual(plan.route(16, 4096).width, 1)

    def test_unmatched_lengths_use_owner_only(self):
        for tokens in (1, 2047, 2049, 3072, 4064, 4097, 8192):
            with self.subTest(tokens=tokens):
                route = self.plan.route(7, tokens)
                self.assertEqual(route, groups.Route(7, 1, (7,), (7,), tokens, tokens))

    def test_configuration_snapshot_and_frozen_route(self):
        devices = [3, 1]
        rules = {2048: 2}
        plan = groups.FixedGroups(devices, rules)
        devices.reverse()
        rules.clear()
        route = plan.route(1, 2048)
        self.assertEqual(route.members, (3, 1))
        with self.assertRaises(TypeError):
            plan.rules[2048] = 1
        with self.assertRaises(FrozenInstanceError):
            route.owner = 3

    def test_invalid_devices_and_membership(self):
        for devices in ([], [0, 0], [0, -1], [0, True], [0, 1.0], {0, 1}):
            with self.subTest(devices=devices), self.assertRaises(ValueError):
                groups.FixedGroups(devices, {2048: 2})
        for owner in (-1, 8, 1.0, False):
            with self.subTest(owner=owner), self.assertRaises(ValueError):
                self.plan.route(owner, 3072)
        for device in (2, False, 0.0):
            with self.subTest(device=device), self.assertRaises(ValueError):
                self.plan.route(1, 2048).rank(device)

    def test_invalid_lengths_widths_and_blocks(self):
        for tokens in (0, -256, False, "2048", 2048.0):
            with self.subTest(tokens=tokens):
                with self.assertRaises(ValueError):
                    self.plan.route(1, tokens)
                with self.assertRaises(ValueError):
                    groups.FixedGroups(range(8), {tokens: 2})
        for width in (0, 3, 16, 2.0, True):
            with self.subTest(width=width), self.assertRaises(ValueError):
                self.plan.groups(width)
        for block in (0, -128, 128.0, True):
            with self.subTest(block=block), self.assertRaises(ValueError):
                groups.FixedGroups(range(8), {2048: 2}, block=block)
        for count, tokens, width in ((6, 4096, 4), (2, 4096, 8), (8, 128, 2), (8, 2049, 2), (8, 256, 4)):
            with self.subTest(count=count, tokens=tokens, width=width), self.assertRaises(ValueError):
                groups.FixedGroups(range(count), {tokens: width})

    def test_rule_syntax(self):
        self.assertEqual(groups.parse_rules(" 2048 : 2, 4096:4 "), {2048: 2, 4096: 4})
        for text in ("", "2048", "2048:2,", "2048:2:4", "2048:2,2048:4", "0:2", "-1:4", "2048:3", "n:2"):
            with self.subTest(text=text), self.assertRaises(ValueError):
                groups.parse_rules(text)


if __name__ == "__main__":
    unittest.main()
