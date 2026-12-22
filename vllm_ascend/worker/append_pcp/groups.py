# SPDX-License-Identifier: Apache-2.0
"""Fixed device groups for append PCP, selected by the exact number of new tokens."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType


def _check_width(width: int) -> None:
    if type(width) is not int or width not in (1, 2, 4, 8):
        raise ValueError(f"PCP width must be 1, 2, 4 or 8, got {width!r}")


def _check_tokens(tokens: int) -> None:
    if type(tokens) is not int or tokens <= 0:
        raise ValueError(f"Expected a positive number of new tokens, got {tokens!r}")


def parse_rules(text: str) -> dict[int, int]:
    """Parse an exact length table such as '2048:2,4096:4'."""
    rules = {}
    for entry in text.split(","):
        fields = [field.strip() for field in entry.split(":")]
        if len(fields) != 2 or not all(field.isdecimal() for field in fields):
            raise ValueError(f"Expected tokens:width, got {entry!r}")
        tokens, width = map(int, fields)
        _check_tokens(tokens)
        _check_width(width)
        if tokens in rules:
            raise ValueError(f"Duplicate PCP rule for {tokens} new tokens")
        rules[tokens] = width
    return rules


@dataclass(frozen=True)
class Route:
    """Keep physical membership fixed and assign logical rank zero to the request owner."""

    owner: int
    width: int
    members: tuple[int, ...]
    order: tuple[int, ...]
    tokens: int
    shard: int

    def rank(self, device: int) -> int:
        if type(device) is not int or device not in self.order:
            raise ValueError(f"Device {device!r} is outside PCP group {self.members}")
        return self.order.index(device)


class FixedGroups:
    """Partition devices in configuration order, independently for each PCP width."""

    def __init__(self, devices: Sequence[int], rules: Mapping[int, int], block: int = 128):
        if not isinstance(devices, Sequence) or not devices or any(type(d) is not int or d < 0 for d in devices):
            raise ValueError("Expected a nonempty ordered sequence of nonnegative device IDs")
        if len(set(devices)) != len(devices):
            raise ValueError("Device IDs must be distinct")
        if type(block) is not int or block <= 0:
            raise ValueError("Block size must be a positive integer")
        if not isinstance(rules, Mapping):
            raise ValueError("Expected a mapping of new token counts to PCP widths")
        self.devices = tuple(devices)
        self.rules = MappingProxyType(dict(rules))
        for tokens, width in self.rules.items():
            _check_tokens(tokens)
            self.groups(width)
            if tokens % (width * block):
                raise ValueError(f"Cannot split {tokens} tokens across {width} devices into {block}-token blocks")

    def groups(self, width: int) -> tuple[tuple[int, ...], ...]:
        _check_width(width)
        count = len(self.devices)
        if count % width:
            raise ValueError(f"PCP width {width} must divide the device count {count}")
        return tuple(self.devices[start : start + width] for start in range(0, count, width))

    def route(self, owner: int, tokens: int) -> Route:
        """Unlisted lengths stay local, including lengths that end in a partial block."""
        if type(owner) is not int or owner not in self.devices:
            raise ValueError(f"Unknown owner device {owner!r}")
        _check_tokens(tokens)
        width = self.rules.get(tokens, 1)
        group, offset = divmod(self.devices.index(owner), width)
        members = self.groups(width)[group]
        order = members[offset:] + members[:offset]
        return Route(owner, width, members, order, tokens, tokens // width)
