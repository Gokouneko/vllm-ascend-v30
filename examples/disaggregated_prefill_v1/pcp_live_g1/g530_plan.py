# SPDX-License-Identifier: Apache-2.0
"""Pair an instrumented early append with a control on the same deployment."""

from g1_verify import LAYERS, require

DEVICE_STAGES = ("qkv", "cache", "attention", "o", "gate_up", "down")


def profile_slot(iteration):
    require(type(iteration) is int and 1 <= iteration <= 6, "Expected a scored G5.30 iteration")
    return "early1" if iteration % 2 else "early2"


def selected_layers(spec, trial):
    if not spec.get("g530_profile"):
        return []
    require(spec.get("g527") is True and spec["chunks"] in (1, 2), "G5.30 requires the G5.27 schedule")
    if trial["slot"] not in ("early1", "early2"):
        return []
    # Exercise events once per owner during warm-up. Never instrument independent KV audits.
    iteration = 1 if trial["warmup"] else trial["iteration"]
    if trial["slot"] != profile_slot(iteration):
        return []
    require(
        trial["mode"] == "C"
        and trial["g521_width"] == 4
        and trial["prefix_phase"] == "prime"
        and trial["hot_method"] == "gather"
        and trial["check"] == "no_readback"
        and not trial["prefix_audit"],
        "Unexpected G5.30 instrumented arm",
    )
    # Each owner visits all 28 layers once over its six matched inputs.
    return list(range(iteration - 1, LAYERS, 6))
