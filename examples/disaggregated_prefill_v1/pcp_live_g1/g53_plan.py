# SPDX-License-Identifier: Apache-2.0
"""Repeat selected G5.2 inputs serially to separate native variability, PCP and padding."""

from __future__ import annotations

from g1_verify import require
from g5_plan import WAKE_MATCH
from g52_plan import RULES

# The original owner selects the input, even when mapping the experiment to a smaller pool.
CASES = ((7, 4096, None), (5, 2048, 0), (1, 2048, 1), (7, 2048, 7))
ARMS = ("native", "split", "padded", "split_repeat", "native_repeat")


def sequence(spec):
    return accuracy_trials(spec, CASES, ARMS, "g53")


def accuracy_trials(spec, cases, arms, version):
    devices = spec["devices"]
    require(
        spec.get(version) is True
        and sum(bool(spec.get(name)) for name in ("g53", "g54", "g55", "g58")) == 1
        and not spec.get("g51")
        and not spec.get("g52")
        and spec["experiment"] == "G5"
        and spec.get("wake_match") == WAKE_MATCH
        and len(devices) in (4, 8)
        and spec["owners"] == devices
        and spec["rules"] == RULES
        and spec["lengths"] == [2048, 4096]
        and spec["background"] == 8
        and spec["bg_output"] == 128
        and spec["seed"] == 19886
        and spec["pad_projections"] is False,
        "Accuracy replay expects 4 or 8 D and the pinned G5.2 inputs. The plan controls projection padding.",
    )
    result = []
    for source, suffix, stream in cases:
        for arm in arms:
            index = len(result)
            result.append(
                dict(
                    index=index,
                    source=source,
                    owner=devices[source % len(devices)],
                    suffix=suffix,
                    stream=stream,
                    arm=arm,
                    mode="B1" if arm.startswith("native") else "C",
                    pad_projections=arm == "padded",
                    seed=spec["seed"] + source,
                    port=spec["link_port"] + index,
                )
            )
    return result
