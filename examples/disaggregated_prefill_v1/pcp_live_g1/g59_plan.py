# SPDX-License-Identifier: Apache-2.0
"""Balance five paths for each owner, with one complete warm-up before scoring."""

from g1_verify import require
from g5_plan import WAKE_MATCH
from g52_plan import RULES
from g58_plan import CASES, GATES, MASKS

ARMS = ("native", "split", "native_triton", "triton", "n6144")


def check_retrieval(spec, stage):
    devices = spec["devices"]
    background = spec["background"]
    expected_load = 16 if stage in ("g521", "g523", "g524") else 8
    require(
        spec.get(stage) is True
        and sum(bool(spec.get(f"g5{i}")) for i in range(1, 25)) == 1
        and spec.get("experiment") == "G5"
        and spec.get("wake_match") == WAKE_MATCH
        and spec.get("linear_backend") == ("original" if stage in ("g520", "g521", "g523", "g524") else "triton")
        and len(devices) == 4
        and spec["owners"] == devices
        and spec["rules"] == RULES
        and spec["lengths"] == ([2048, 3072, 4096] if stage in ("g523", "g524") else [2048, 4096])
        and (background is None if stage == "g520" else type(background) is int and background == expected_load)
        and spec["bg_output"] == 128
        and spec["pad_projections"] is False
        and type(spec["seed"]) is int
        and spec["seed"] > 0,
        "Retrieval expects four D, all owners, the planned lengths and decode load, 128 outputs and no padding",
    )


def retrieval_trial(spec, index, case, iteration, arm):
    source, suffix, _ = CASES[case]
    return dict(
        index=index,
        source=source,
        owner=spec["devices"][source % 4],
        suffix=suffix,
        seed=spec["seed"] + case * 16 + iteration + (suffix // 2048 if case >= 2 else 0),
        iteration=iteration,
        warmup=iteration == 0,
        arm=arm,
        mode="B1" if arm.startswith("native") else "C",
        port=spec["link_port"] + index,
        gate_impl=GATES[arm],
        operators=list(MASKS[arm]),
        projections=[],
        pad_projections=False,
    )


def sequence(spec):
    check_retrieval(spec, "g59")
    result = []
    for iteration in range(len(ARMS) + 1):
        for case in range(len(CASES)):
            # A balanced Latin square and its reverse give all ordered neighbours for each length.
            order = ARMS
            if iteration:
                order = tuple(ARMS[(iteration - 1 + offset) % len(ARMS)] for offset in (0, 1, -1, 2, -2))
                if case >= 2:
                    order = order[::-1]
            for arm in order:
                result.append(retrieval_trial(spec, len(result), case, iteration, arm))
    return result
