# SPDX-License-Identifier: Apache-2.0
"""Isolate the decoder output projection at the G3 shape with a reproducible delayed divergence."""

from __future__ import annotations

from itertools import permutations

from g1_verify import require

ARMS = ("B1", "C", "O")
FOCUS = 11
STAGES = ("qkv_in", "qkv_out", "o_in", "o_out", "mlp_out")
REPLAYS = ("repeat", "short", "padded")


def trials(plan):
    require(
        plan.get("g3") is True
        and plan.get("g32") is True
        and not plan.get("g31")
        and plan["lengths"] == [4096]
        and plan["backgrounds"] == [16]
        and plan["pairs"] == 6,
        "G3.2 needs six balanced triples at suffix 4096 and 16 streams",
    )
    # The first C establishes the one resident link. O uses the exact C KV and attention protocol.
    orders = [("C", "B1", "O"), *permutations(ARMS)]
    sequence = []
    for group, order in enumerate(orders):
        for label in order:
            sequence.append(
                dict(
                    index=len(sequence),
                    cell=0,
                    pair=group,
                    mode="B1" if label == "B1" else "C",
                    suffix=4096,
                    background=16,
                    g32_label=label,
                )
            )
    return sequence
