# SPDX-License-Identifier: Apache-2.0
"""Four physical D MLP layouts at the G3.2 mixed decode shape."""

from __future__ import annotations

from g1_verify import require

ARMS = ("B1", "C", "M", "S")
INNER = ("gate_up_out", "down_in", "down_out")
STAGES = ("qkv_in", "qkv_out", "o_in", "o_out", "mlp_in", *INNER, "mlp_out")
REPLAYS = ("repeat", "short", "padded", "head", "decode")


def rows(label, peers, half):
    require(label in ARMS and half > 0 and half % 2 == 0, "Invalid G3.3 MLP shape")
    if label == "S":
        return [peers + half // 2, half // 2]
    return [peers + (half if label == "C" else 2 * half)]


def trials(plan):
    require(
        plan.get("g3") is True
        and plan.get("g33") is True
        and not plan.get("g31")
        and not plan.get("g32")
        and plan["lengths"] == [4096]
        and plan["backgrounds"] == [16]
        and plan["pairs"] == 8,
        "G3.3 requires eight four-arm groups at suffix 4096 with 16 streams",
    )
    # Warm C first to open the link. Each four-group block balances both position and ordered neighbours.
    orders = [("C", "B1", "M", "S")]
    for labels in (ARMS, ("S", "C", "B1", "M")):
        for start in range(4):
            orders.append(tuple(labels[(start + k) % 4] for k in (0, 1, 3, 2)))
    return [
        dict(
            index=4 * group + j,
            cell=0,
            pair=group,
            mode="B1" if arm == "B1" else "C",
            suffix=4096,
            background=16,
            g33_label=arm,
        )
        for group, order in enumerate(orders)
        for j, arm in enumerate(order)
    ]
