# SPDX-License-Identifier: Apache-2.0
"""Balance five paths for each owner, with one complete warm-up before scoring."""

from g1_verify import require
from g5_plan import WAKE_MATCH
from g52_plan import RULES
from g58_plan import CASES, GATES, MASKS

ARMS = ("native", "split", "native_triton", "triton", "n6144")


def sequence(spec):
    devices = spec["devices"]
    require(
        spec.get("g59") is True
        and not any(spec.get(f"g5{i}") for i in range(1, 9))
        and spec.get("experiment") == "G5"
        and spec.get("wake_match") == WAKE_MATCH
        and spec.get("linear_backend") == "triton"
        and len(devices) == 4
        and spec["owners"] == devices
        and spec["rules"] == RULES
        and spec["lengths"] == [2048, 4096]
        and spec["background"] == 8
        and spec["bg_output"] == 128
        and spec["pad_projections"] is False
        and type(spec["seed"]) is int
        and spec["seed"] > 0,
        "G5.9 expects four D, all owners, 2048:2,4096:4, 8 streams of 128 tokens and no padding",
    )
    result = []
    for iteration in range(len(ARMS) + 1):
        for case, (source, suffix, _) in enumerate(CASES):
            # A balanced Latin square and its reverse give all ordered neighbours for each length.
            order = ARMS
            if iteration:
                order = tuple(ARMS[(iteration - 1 + offset) % len(ARMS)] for offset in (0, 1, -1, 2, -2))
                if case >= 2:
                    order = order[::-1]
            for arm in order:
                i = len(result)
                result.append(
                    dict(
                        index=i,
                        source=source,
                        owner=devices[source % 4],
                        suffix=suffix,
                        seed=spec["seed"] + case * 16 + iteration + (suffix // 2048 if case >= 2 else 0),
                        iteration=iteration,
                        warmup=iteration == 0,
                        arm=arm,
                        mode="B1" if arm.startswith("native") else "C",
                        port=spec["link_port"] + i,
                        gate_impl=GATES[arm],
                        operators=list(MASKS[arm]),
                        projections=[],
                        pad_projections=False,
                    )
                )
    return result
