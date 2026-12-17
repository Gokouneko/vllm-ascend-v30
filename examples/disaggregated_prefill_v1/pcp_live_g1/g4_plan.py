# SPDX-License-Identifier: Apache-2.0
"""Trace and calibrate segmented PCP, then interleave fresh AUTO probes with independent native controls."""

from __future__ import annotations

from g1_verify import require

LENGTHS = (2048, 3072, 4096)
BACKGROUNDS = (8, 16)
SHAPES = ((4096, 16), (2048, 8), (3072, 16), (4096, 8), (2048, 16), (3072, 8))
PAIRS = 4
TRACE_PAIRS = 2
FOCUS_SHAPE = (4096, 16)
RECHECK = {
    (4096, 16): "S",
    (4096, 8): "OS",
    (3072, 16): "M",
    (3072, 8): "M",
    (2048, 16): "M",
    (2048, 8): "OM",
}
R_STAGES = ("qkv_in", "qkv_out", "o_in", "o_out", "mlp_in", "gate_up_out", "down_in", "down_out", "mlp_out")
REPLAYS = {
    "repeat_o": "o_out",
    "local_o": "o_out",
    "repeat_mlp": "mlp_out",
    "S": "mlp_out",
    "local_mlp": "mlp_out",
    "decode_mlp": "mlp_out",
}


def pair_counts(recheck, shape):
    trace, timed = (4, 16) if recheck and shape == FOCUS_SHAPE else (TRACE_PAIRS, PAIRS)
    return dict(trace=trace, calibration=timed, validation=timed)


def _rounds(recheck, phase):
    # Distribute the extra 4096x16 pairs across the entire phase. Alternate arm order within each shape.
    counts = [pair_counts(recheck, shape)[phase] for shape in SHAPES]
    rounds = max(counts)
    for i in range(rounds):
        for offset in range(len(SHAPES)):
            cell = (offset + i) % len(SHAPES)
            stride = rounds // counts[cell]
            if i % stride == (cell - 1) % stride:
                yield cell, i // stride + 1


def trials(plan):
    recheck = plan.get("g4r") is True
    accuracy_only = plan.get("accuracy_only", False)
    require(
        plan.get("g3") is True
        and (plan.get("g4") is True) != recheck
        and (accuracy_only is False or (accuracy_only is True and recheck))
        and not any(plan.get(v) for v in ("g31", "g32", "g33", "g34"))
        and plan["lengths"] == list(LENGTHS)
        and plan["backgrounds"] == list(BACKGROUNDS)
        and plan["pairs"] == PAIRS,
        "Unexpected G4 calibration dimensions",
    )
    sequence = []
    phases = ("trace",) if accuracy_only else ("trace", "calibration", "validation")
    for phase in phases:
        other = "AUTO" if phase == "validation" else "C"
        for cell, pair in _rounds(recheck, phase):
            suffix, background = SHAPES[cell]
            for mode in (other, "B1") if (pair + cell) % 2 else ("B1", other):
                trial = dict(
                    index=len(sequence),
                    cell=cell,
                    pair=pair,
                    mode=mode,
                    phase=phase,
                    suffix=suffix,
                    background=background,
                )
                if recheck:
                    trial["g4_candidate"] = RECHECK[suffix, background]
                if accuracy_only:
                    trial["accuracy_only"] = True
                sequence.append(trial)
    return sequence
