# SPDX-License-Identifier: Apache-2.0
"""Separate mixed-state diagnosis and paired timing within one resident experiment."""

from __future__ import annotations

from g1_verify import require

ARMS = ("B1", "M", "S", "D16")
PHASES = (("trace", 4), ("timing", 8))
STAGES = ("qkv_in", "qkv_out", "mlp_in", "gate_up_out", "mlp_out")


def heights(label, n, half):
    if label in ("OM", "OS"):
        label = label[1:]
    require(label in ARMS and n > 0 and half > 0 and half % 2 == 0, "Invalid G3.4 rows")
    if label == "D16":
        return [n, half]
    if label == "S":
        return [n + half // 2, half // 2]
    return [n + 2 * half]


def trials(plan):
    require(
        plan.get("g3") is True
        and plan.get("g34") is True
        and not any(plan.get(v) for v in ("g31", "g32", "g33"))
        and plan["lengths"] == [4096]
        and plan["backgrounds"] == [16]
        and plan["pairs"] == 8,
        "G3.4 requires the 4096 by 16 fixed workload",
    )
    sequence = []
    for cell, (phase, count) in enumerate(PHASES):
        # Each phase has its own warmups. Balance position and ordered neighbours in blocks of four.
        orders = [("M", "B1", "S", "D16")]
        for labels in (ARMS, ("D16", "M", "B1", "S")):
            for start in range(4):
                orders.append(tuple(labels[(start + offset) % 4] for offset in (0, 1, 3, 2)))
        for group, order in enumerate(orders[: count + 1]):
            for label in order:
                sequence.append(
                    dict(
                        index=len(sequence),
                        cell=cell,
                        pair=group,
                        mode="B1" if label == "B1" else "C",
                        suffix=4096,
                        background=16,
                        g34_label=label,
                        phase=phase,
                    )
                )
    return sequence
