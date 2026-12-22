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
    if plan.get("g4j"):
        import g4j_plan

        return g4j_plan.trials(plan)
    if plan.get("g4i"):
        import g4i_plan

        return g4i_plan.trials(plan)
    if plan.get("g4h"):
        import g4h_plan

        return g4h_plan.trials(plan)
    if plan.get("g4g"):
        import g4g_plan

        return g4g_plan.trials(plan)
    if plan.get("g4f"):
        import g4f_plan

        return g4f_plan.trials(plan)
    if plan.get("g4e"):
        import g4e_plan

        return g4e_plan.trials(plan)
    if plan.get("g4d"):
        import g4d_plan

        return g4d_plan.trials(plan)
    if plan.get("g4c"):
        import g4c_plan

        return g4c_plan.trials(plan)
    if plan.get("g4b"):
        import g4b_plan

        return g4b_plan.trials(plan)
    if plan.get("g4a"):
        import g4a_plan

        return g4a_plan.trials(plan)
    if plan.get("g4") or plan.get("g4r"):
        import g4_plan

        return g4_plan.trials(plan)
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
    """Reserve fixed exchanges. G4 can append one accepted AUTO exchange at a time afterwards."""
    from g2_transport import wire

    prefix = cfg.layers + 1
    messages = wire(cfg)[:prefix]
    dynamic = False
    for trial in sequence:
        if trial["mode"] == "AUTO":
            dynamic = True
        if trial["mode"] == "C":
            require(not dynamic, "Cannot reserve a fixed PCP exchange after AUTO")
            if "chunks" in trial:
                import g4j_plan

                for j in range(trial["chunks"]):
                    messages.extend(wire(g4j_plan.layout(cfg, trial, j))[prefix:])
            else:
                messages.extend(wire(layout_for(cfg, trial))[prefix:])
    return messages
