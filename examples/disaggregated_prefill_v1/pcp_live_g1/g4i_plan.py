# SPDX-License-Identifier: Apache-2.0
"""Repeat G4H input 2 at 4096 x 16, moving append injection one received token later."""

from __future__ import annotations

import g4c_plan
import g4f_plan
import g4g_plan
from g1_verify import require

SEED = 19884
STREAM = 2
READY = 33
LENGTHS = (4096,)
BACKGROUNDS = (16,)
SHAPES = ((4096, 16),)
ARMS = g4g_plan.ARMS
PAIRS = 2 * len(g4g_plan.ORDERS)


def order(cell, pair):
    require(cell == 0 and 0 <= pair <= PAIRS, "Unknown G4I cell or group")
    # Mirror the two halves of G4G for a single input. E must warm the link first.
    return g4g_plan.order(cell, 2 * pair)


def trials(plan):
    require(
        plan.get("g3") is True
        and plan.get("g4i") is True
        and plan.get("accuracy_only", False) is False
        and not any(
            plan.get(k)
            for k in ("g31", "g32", "g33", "g34", "g4", "g4r", "g4a", "g4b", "g4c", "g4d", "g4e", "g4f", "g4g", "g4h")
        )
        and plan["lengths"] == list(LENGTHS)
        and plan["backgrounds"] == list(BACKGROUNDS)
        and plan["pairs"] == PAIRS
        and plan["frozen_rows"] == g4c_plan.layouts()
        and plan["e_layouts"] == g4f_plan.layouts(),
        "Expected the fixed G4I repeat with the original G4H layouts",
    )
    suffix, n = SHAPES[0]
    sequence = []
    for pair in range(PAIRS + 1):
        for label in order(0, pair):
            sequence.append(
                dict(
                    index=len(sequence),
                    cell=0,
                    pair=pair,
                    background=n,
                    suffix=suffix,
                    mode="AUTO" if label == "E" else "B1",
                    append_arm="E" if label == "E" else "B1",
                    g4f_arm=label,
                    g4c_stream=STREAM,
                    g4_candidate="OM",
                    phase="timing" if pair else "warmup",
                    accuracy_only=False,
                )
            )
    return sequence
