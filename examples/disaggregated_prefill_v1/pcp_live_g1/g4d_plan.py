# SPDX-License-Identifier: Apache-2.0
"""Use the same mixed inputs to isolate the effect of removing H and then D padding."""

from __future__ import annotations

import g4c_plan
from g1_verify import require
from g4_plan import BACKGROUNDS, LENGTHS, SHAPES
from g4b_plan import OPS

ARMS = ("L", "B1", "H0", "U")
GROUPS = 4


def geometry(side, n, suffix, arm):
    require(arm in ("L", "H0", "U"), "Unknown G4D split")
    frozen = g4c_plan.geometry(side, n, suffix)
    if arm == "L" or (side == "D" and arm == "H0"):
        return frozen
    return {op: [suffix // 2 + (n if side == "D" else 0), 0] for op in OPS}


def trials(plan):
    require(
        plan.get("g3") is True
        and plan.get("g4d") is True
        and plan.get("accuracy_only") is True
        and not any(plan.get(k) for k in ("g31", "g32", "g33", "g34", "g4", "g4r", "g4a", "g4b", "g4c"))
        and plan["lengths"] == list(LENGTHS)
        and plan["backgrounds"] == list(BACKGROUNDS)
        and plan["pairs"] == GROUPS
        and plan["frozen_rows"] == g4c_plan.layouts(),
        "Expected the fixed G4D accuracy sweep",
    )
    sequence = []
    for cell, (suffix, background) in enumerate(SHAPES):
        for group in range(GROUPS):
            # Each stream's second visit reverses its first order. One B1 control per group.
            offset = (cell + group % 2) % len(ARMS)
            arms = ARMS[offset:] + ARMS[:offset]
            for arm in arms if group < 2 else arms[::-1]:
                sequence.append(
                    dict(
                        index=len(sequence),
                        cell=cell,
                        pair=group + 1,
                        suffix=suffix,
                        background=background,
                        mode="B1" if arm == "B1" else "C",
                        append_arm=arm,
                        phase="trace",
                        accuracy_only=True,
                        g4_candidate="OM",
                        g4c_stream=group % 2 + 1,
                    )
                )
    return sequence
