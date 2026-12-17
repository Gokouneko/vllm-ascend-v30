# SPDX-License-Identifier: Apache-2.0
"""Trace and calibrate segmented PCP, then interleave fresh AUTO probes with independent native controls."""

from __future__ import annotations

from g1_verify import require

LENGTHS = (2048, 3072, 4096)
BACKGROUNDS = (8, 16)
SHAPES = ((4096, 16), (2048, 8), (3072, 16), (4096, 8), (2048, 16), (3072, 8))
PAIRS = 4
TRACE_PAIRS = 2


def trials(plan):
    require(
        plan.get("g3") is True
        and plan.get("g4") is True
        and not any(plan.get(v) for v in ("g31", "g32", "g33", "g34"))
        and plan["lengths"] == list(LENGTHS)
        and plan["backgrounds"] == list(BACKGROUNDS)
        and plan["pairs"] == PAIRS,
        "Unexpected G4 calibration dimensions",
    )
    sequence = []
    for phase, count in (("trace", TRACE_PAIRS), ("calibration", PAIRS), ("validation", PAIRS)):
        other = "AUTO" if phase == "validation" else "C"
        for pair in range(1, count + 1):
            for offset in range(len(SHAPES)):
                cell = (offset + pair - 1) % len(SHAPES)
                suffix, background = SHAPES[cell]
                for mode in (other, "B1") if (pair + cell) % 2 else ("B1", other):
                    sequence.append(
                        dict(
                            index=len(sequence),
                            cell=cell,
                            pair=pair,
                            mode=mode,
                            phase=phase,
                            suffix=suffix,
                            background=background,
                        )
                    )
    return sequence
