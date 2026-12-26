# SPDX-License-Identifier: Apache-2.0
"""Validate the G5.31 cutoff on independent seeds and adjacent block-aligned lengths."""

from g1_verify import require
from g5_sweeps import CONFIRM_LENGTHS, CONFIRM_LOADS, CONFIRM_RULES, CONFIRM_SEED
from g59_plan import check_retrieval
from g513_plan import ABBA, BAAB
from g523_plan import OWNERS
from g531_plan import grid

# A pair of orders per iteration, one per owner. Across 12 inputs every length
# occurs three times per position and every ordered adjacency occurs three times.
ORDERS = (
    ((0, 1, 3, 2), (1, 3, 2, 0)),
    ((1, 2, 0, 3), (2, 0, 3, 1)),
    ((2, 3, 1, 0), (0, 2, 3, 1)),
    ((3, 0, 2, 1), (2, 1, 0, 3)),
    ((0, 1, 2, 3), (3, 0, 1, 2)),
    ((1, 3, 0, 2), (3, 2, 1, 0)),
)


def _conditions():
    for i, orders in enumerate(ORDERS):
        for owner in (1, 0) if i % 2 == 0 else (0, 1):
            for pos in orders[owner]:
                # Vary timing order independently of which load is visited first.
                shift = owner + pos
                loads = CONFIRM_LOADS if (i + shift) % 2 == 0 else CONFIRM_LOADS[::-1]
                for load in loads:
                    flip = (i >= 3) + shift + CONFIRM_LOADS.index(load)
                    yield OWNERS[owner], i + 1, CONFIRM_LENGTHS[pos], load, ABBA if flip % 2 else BAAB


def sequence(spec):
    check_retrieval(spec, "g520", rules=CONFIRM_RULES, lengths=CONFIRM_LENGTHS)
    require(
        spec.get("g531_trigger") is True
        and spec.get("g532_confirm") is True
        and type(spec.get("budget")) is int
        and spec["budget"] == 8192
        and spec["seed"] == CONFIRM_SEED,
        "G5.32 requires the held-out seed and the original single-step budget",
    )
    return grid(spec, CONFIRM_LENGTHS, CONFIRM_LOADS, _conditions())
