# SPDX-License-Identifier: Apache-2.0
"""Freeze the G4E run 1 selections and alternate the order of matched six-run timing groups."""

from __future__ import annotations

import g4c_plan
import g4d_plan
import g4e_plan
from g1_verify import require
from g4_plan import BACKGROUNDS, LENGTHS, SHAPES

ARMS = ("B1", "R", "L", "E", "H0", "U")
PAIRS = 8
STREAMS = (1, 2)
WARMUP = ("L", "E", "H0", "U", "B1", "R")
# Keep L/E and H0/U adjacent. R is an independent repeat of the original B1 path.
ORDERS = (
    ("B1", "E", "L", "R", "H0", "U"),
    ("H0", "U", "B1", "L", "E", "R"),
    ("B1", "U", "H0", "R", "L", "E"),
    ("E", "L", "B1", "U", "H0", "R"),
)


def geometry(side, n, suffix, arm):
    if arm == "E":
        return g4e_plan.geometry(side, n, suffix, arm)
    return g4d_plan.geometry(side, n, suffix, arm)


def selected(side, n, suffix):
    """Return G4E run 1 active rows, physical height and placement for each projection."""
    local = geometry(side, n, suffix, "E")["mlp"][0]
    if suffix == 2048:
        gate = [[local - 512, 640, 0], [512, 640, 0]]
    else:
        gate = [[local, *geometry(side, n, suffix, "L")["mlp"]]]
    return dict(gate_up=gate, down=[[local, local, 0]])


def layouts():
    return {f"{u}/{n}": {side: selected(side, n, u) for side in ("D", "H")} for u, n in SHAPES}


def order(cell, pair):
    if not pair:
        return WARMUP
    visit, stream = divmod(pair - 1, len(STREAMS))
    labels = ORDERS[(cell + 2 * stream + visit // 2) % len(ORDERS)]
    return labels[::-1] if (cell + stream + visit) % 2 else labels


def trials(plan):
    require(
        plan.get("g3") is True
        and plan.get("g4f") is True
        and not any(
            plan.get(k)
            for k in ("g31", "g32", "g33", "g34", "g4", "g4r", "g4a", "g4b", "g4c", "g4d", "g4e", "accuracy_only")
        )
        and plan["lengths"] == list(LENGTHS)
        and plan["backgrounds"] == list(BACKGROUNDS)
        and plan["pairs"] == PAIRS
        and plan["frozen_rows"] == g4c_plan.layouts()
        and plan["e_layouts"] == layouts(),
        "Expected fixed G4F timing with the recorded G4C and G4E layouts",
    )
    sequence = []
    for pair in range(PAIRS + 1):
        for start in range(len(SHAPES)):
            cell = (start + pair) % len(SHAPES)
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
                        g4c_stream=STREAMS[max(0, pair - 1) % len(STREAMS)],
                        g4_candidate="OM",
                        phase="timing" if pair else "warmup",
                        accuracy_only=False,
                    )
                )
    return sequence
