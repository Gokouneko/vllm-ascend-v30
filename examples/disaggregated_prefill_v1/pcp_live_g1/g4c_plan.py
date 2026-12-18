# SPDX-License-Identifier: Apache-2.0
"""Locked rows from G4B run 1. No layout search, calibration or AUTO decision during G4C."""

from __future__ import annotations

from g1_verify import require
from g4_plan import BACKGROUNDS, LENGTHS, SHAPES
from g4b_plan import OPS, candidates

# Each tuple is (qkv, o_proj, mlp) in physical rows, first D and then H.
# The only nonzero offsets selected by G4B were H's full-height operations.
ROWS = {
    (2048, 8): ((1048, 1160, 2056), (1088, 1280, 2056)),
    (2048, 16): ((1056, 2064, 2064), (1088, 2064, 2064)),
    (3072, 8): ((1544, 2312, 2312), (1536, 2312, 2312)),
    (3072, 16): ((1552, 2320, 2320), (1536, 2320, 2320)),
    (4096, 8): ((2056, 2120, 4104), (2048, 2112, 4104)),
    (4096, 16): ((2064, 2128, 4112), (2048, 2112, 4112)),
}
PAIRS = 8
STREAMS = (1, 2)
# Check each input before and after all timed work, reversing order on the second visit.
ROUNDS = (
    ("trace", 1),
    ("trace", 2),
    ("warmup", 0),
    *(("timing", i + 1) for i in range(PAIRS)),
    ("trace", 3),
    ("trace", 4),
)


def geometry(side, n, suffix):
    require(side in ("D", "H") and (suffix, n) in ROWS, "No frozen G4C layout")
    heights = ROWS[suffix, n][int(side == "H")]
    return {
        op: [height, n + suffix // 2 if side == "H" and height == n + suffix else 0] for op, height in zip(OPS, heights)
    }


def layouts():
    table = {}
    for suffix, n in SHAPES:
        sides = {side: geometry(side, n, suffix) for side in ("D", "H")}
        for side, mapping in sides.items():
            grid = candidates(side, n, suffix)
            require(set(mapping) == set(OPS) and all(tuple(v) in grid for v in mapping.values()), "Invalid G4B rows")
        table[f"{suffix}/{n}"] = sides
    return table


def trials(plan):
    require(
        plan.get("g3") is True
        and plan.get("g4c") is True
        and not any(plan.get(k) for k in ("g31", "g32", "g33", "g34", "g4", "g4r", "g4a", "g4b", "accuracy_only"))
        and plan["lengths"] == list(LENGTHS)
        and plan["backgrounds"] == list(BACKGROUNDS)
        and plan["pairs"] == PAIRS
        and plan["frozen_rows"] == layouts(),
        "Expected the fixed G4C sweep",
    )
    sequence = []
    for cycle, (phase, pair) in enumerate(ROUNDS):
        for i in range(len(SHAPES)):
            cell = (i + cycle) % len(SHAPES)
            suffix, n = SHAPES[cell]
            repeat, stream = divmod(max(0, pair - 1), len(STREAMS))
            order = ("B1", "L") if (cell + repeat + stream) % 2 else ("L", "B1")
            for arm in order:
                sequence.append(
                    dict(
                        index=len(sequence),
                        cell=cell,
                        pair=pair,
                        background=n,
                        suffix=suffix,
                        mode="B1" if arm == "B1" else "C",
                        phase=phase,
                        accuracy_only=phase == "trace",
                        append_arm=arm,
                        g4_candidate="OM",
                        g4c_stream=STREAMS[stream],
                    )
                )
    return sequence
