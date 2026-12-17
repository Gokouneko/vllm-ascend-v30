# SPDX-License-Identifier: Apache-2.0
"""Resident fixed-prefix trials over complete, block-aligned append sizes."""

from __future__ import annotations

from dataclasses import replace

import g22_plan
from g1_verify import require
from g2_client import SUFFIXES

MIN_OUTPUT = 96
MAX_OUTPUT = 512


def trials(plan):
    """Give every shape a separate C/B1 calibration before its balanced measured pairs."""
    lengths = plan["lengths"]
    backgrounds = plan["backgrounds"]
    require(
        lengths and all(type(v) is int and v in SUFFIXES for v in lengths) and len(set(lengths)) == len(lengths),
        "Expected distinct supported suffix sizes",
    )
    require(
        backgrounds
        and all(type(v) is int and 1 <= v <= 16 for v in backgrounds)
        and len(set(backgrounds)) == len(backgrounds),
        "Expected distinct background counts in 1..16",
    )
    require(plan["pairs"] in (2, 4), "Use two or four balanced G3 pairs per shape")
    sequence = []
    for i, suffix in enumerate(lengths):
        for j, background in enumerate(backgrounds):
            cell = i * len(backgrounds) + j
            for trial in g22_plan.trials(plan["pairs"]):
                sequence.append(
                    dict(
                        index=len(sequence),
                        cell=cell,
                        pair=trial["pair"],
                        mode=trial["mode"],
                        suffix=suffix,
                        background=background,
                    )
                )
    return sequence


def suite_trials(plan):
    if plan.get("g34"):
        import g34_plan

        return g34_plan.trials(plan)
    if plan.get("g33"):
        import g33_plan

        return g33_plan.trials(plan)
    if plan.get("g32"):
        import g32_plan

        return g32_plan.trials(plan)
    if plan.get("g31"):
        import g31_plan

        return g31_plan.trials(plan)
    return trials(plan) if plan.get("g3") else g22_plan.trials(plan["pairs"])


def layout_for(cfg, trial):
    if "suffix" not in trial:
        return cfg
    suffix = trial["suffix"]
    require(suffix > 0 and suffix % (2 * cfg.block) == 0, "Expected two complete block-aligned halves")
    return replace(cfg, half=suffix // 2)


def suite_wire(cfg, sequence):
    """Agree on the exact shapes of all broadcasts before D and H open their one link."""
    from g2_transport import wire

    prefix = cfg.layers + 1
    messages = wire(cfg)[:prefix]
    for trial in sequence:
        if trial["mode"] == "C":
            messages.extend(wire(layout_for(cfg, trial))[prefix:])
    return messages
