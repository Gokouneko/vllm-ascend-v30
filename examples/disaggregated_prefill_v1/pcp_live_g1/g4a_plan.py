# SPDX-License-Identifier: Apache-2.0
"""Matched append precision controls. Each group reuses only its own native reference."""

from __future__ import annotations

from g1_verify import require
from g4_plan import BACKGROUNDS, LENGTHS, RECHECK, SHAPES

GROUPS = 2


def arms(suffix):
    # The two short loads already differ in the first KV write. Isolate the QKV change there.
    return ("R", "B1", "Q", "F") if suffix == 2048 else ("R", "B1", "F")


def trials(plan):
    require(
        plan.get("g3") is True
        and plan.get("g4a") is True
        and plan.get("accuracy_only") is True
        and not any(plan.get(k) for k in ("g31", "g32", "g33", "g34", "g4", "g4r"))
        and plan["lengths"] == list(LENGTHS)
        and plan["backgrounds"] == list(BACKGROUNDS)
        and plan["pairs"] == GROUPS,
        "Invalid G4A accuracy sweep",
    )
    sequence = []
    for cell, (suffix, n) in enumerate(SHAPES):
        order = arms(suffix)
        for group, labels in enumerate((order, order[::-1]), 1):
            for label in labels:
                sequence.append(
                    dict(
                        index=len(sequence),
                        cell=cell,
                        pair=group,
                        background=n,
                        suffix=suffix,
                        mode="B1" if label == "B1" else "C",
                        phase="trace",
                        accuracy_only=True,
                        append_arm=label,
                        g4_candidate="OM" if label == "F" else RECHECK[suffix, n],
                    )
                )
    return sequence
