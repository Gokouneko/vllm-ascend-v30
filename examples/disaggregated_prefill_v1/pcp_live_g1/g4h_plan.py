# SPDX-License-Identifier: Apache-2.0
"""Interleave native repeats, a forced split and live admission on held-out append inputs."""

from __future__ import annotations

import g4c_plan
import g4f_plan
from g1_verify import require

LENGTHS = (2048, 4096)
BACKGROUNDS = (8, 16)
SHAPES = ((4096, 8), (4096, 16), (2048, 8))
ARMS = ("B1", "R", "E", "A")
STREAMS = (1, 2)
# Williams design. Within each input and half, every directed adjacency occurs exactly once.
ORDERS = (
    ("B1", "R", "A", "E"),
    ("R", "E", "B1", "A"),
    ("E", "A", "R", "B1"),
    ("A", "B1", "E", "R"),
)
PAIRS = 2 * len(STREAMS) * len(ORDERS)


def order(cell, pair):
    if pair == 0:
        # The first trial accounts for the immutable prefix transfer and must use the helper.
        return ("E", "B1", "A", "R")
    visit, stream = divmod(pair - 1, len(STREAMS))
    labels = ORDERS[(visit + 2 * stream + cell) % len(ORDERS)]
    return labels[::-1] if visit >= len(ORDERS) else labels


def trials(plan):
    require(
        plan.get("g3") is True
        and plan.get("g4h") is True
        and plan.get("accuracy_only", False) is False
        and not any(
            plan.get(k)
            for k in ("g31", "g32", "g33", "g34", "g4", "g4r", "g4a", "g4b", "g4c", "g4d", "g4e", "g4f", "g4g")
        )
        and plan["lengths"] == list(LENGTHS)
        and plan["backgrounds"] == list(BACKGROUNDS)
        and plan["pairs"] == PAIRS
        and plan["frozen_rows"] == g4c_plan.layouts()
        and plan["e_layouts"] == g4f_plan.layouts(),
        "Expected the fixed G4H admission sweep with the G4F projection layouts",
    )
    sequence = []
    for pair in range(PAIRS + 1):
        stream = STREAMS[max(0, pair - 1) % len(STREAMS)]
        for offset in range(len(SHAPES)):
            cell = (offset + pair) % len(SHAPES)
            suffix, n = SHAPES[cell]
            for label in order(cell, pair):
                # Both E and A reserve their exchanges on demand. Only A leaves the execution path undecided.
                arm = {"B1": "B1", "R": "B1", "E": "E", "A": "AUTO"}[label]
                sequence.append(
                    dict(
                        index=len(sequence),
                        cell=cell,
                        pair=pair,
                        background=n,
                        suffix=suffix,
                        mode="B1" if arm == "B1" else "AUTO",
                        append_arm=arm,
                        g4f_arm=label,
                        g4c_stream=stream,
                        g4_candidate="OM",
                        phase="timing" if pair else "warmup",
                        accuracy_only=False,
                    )
                )
    return sequence
