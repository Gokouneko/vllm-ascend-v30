# SPDX-License-Identifier: Apache-2.0
"""Repeat the frozen 4096-token E path against two independent native runs in balanced triples."""

from __future__ import annotations

import g4c_plan
import g4f_plan
from g1_verify import require

LENGTHS = (4096,)
BACKGROUNDS = (8, 16)
SHAPES = ((4096, 8), (4096, 16))
ARMS = ("B1", "R", "E")
STREAMS = (1, 2)
# Each rotation puts E in a different slot. The reversed rotations swap the two native controls.
ROTATIONS = (ARMS, ("R", "E", "B1"), ("E", "B1", "R"))
ORDERS = ROTATIONS + tuple(labels[::-1] for labels in ROTATIONS)
PAIRS = 2 * len(STREAMS) * len(ORDERS)


def order(cell, pair):
    if pair == 0:
        return ("E", "B1", "R")
    visit, stream = divmod(pair - 1, len(STREAMS))
    labels = ORDERS[(visit + 2 * stream + cell) % len(ORDERS)]
    # Mirror the first six visits to each input in the second half of the sweep.
    return labels[::-1] if visit >= len(ORDERS) else labels


def trials(plan):
    require(
        plan.get("g3") is True
        and plan.get("g4g") is True
        and plan.get("accuracy_only", False) is False
        and not any(
            plan.get(k) for k in ("g31", "g32", "g33", "g34", "g4", "g4r", "g4a", "g4b", "g4c", "g4d", "g4e", "g4f")
        )
        and plan["lengths"] == list(LENGTHS)
        and plan["backgrounds"] == list(BACKGROUNDS)
        and plan["pairs"] == PAIRS
        and plan["frozen_rows"] == g4c_plan.layouts()
        and plan["e_layouts"] == g4f_plan.layouts(),
        "Expected G4G timing on the two 4096-token loads with the frozen G4F layouts",
    )
    sequence = []
    for pair in range(PAIRS + 1):
        visit, stream = divmod(max(0, pair - 1), len(STREAMS))
        # For each input, each permutation runs once before and once after the other load.
        for offset in range(len(SHAPES)):
            cell = (offset + visit + stream) % len(SHAPES)
            suffix, n = SHAPES[cell]
            for label in order(cell, pair):
                arm = "B1" if label == "R" else label
                sequence.append(
                    dict(
                        index=len(sequence),
                        cell=cell,
                        pair=pair,
                        background=n,
                        suffix=suffix,
                        mode="B1" if arm == "B1" else "C",
                        append_arm=arm,
                        g4f_arm=label,
                        g4c_stream=STREAMS[stream],
                        g4_candidate="OM",
                        phase="timing" if pair else "warmup",
                        accuracy_only=False,
                    )
                )
    return sequence
