# SPDX-License-Identifier: Apache-2.0
"""Screen MLP projections independently on the first L of each shape. Never fit on input 2."""

from __future__ import annotations

import json

import g4c_plan
from g1_verify import LAYERS, require
from g4_plan import BACKGROUNDS, LENGTHS, SHAPES
from g22_plan import trial_dir

OPS = ("gate_up", "down")
ARMS = ("L", "B1", "E")
GROUPS = 4


def geometry(side, n, suffix, arm):
    """QKV and attention output use L. E applies padding inside the MLP instead of around it."""
    require(arm in ("L", "E"), "Expected a G4E split")
    rows = g4c_plan.geometry(side, n, suffix)
    if arm == "E":
        rows["mlp"] = [suffix // 2 + (n if side == "D" else 0), 0]
    return rows


def candidates(side, n, suffix):
    """Each block is [valid rows, physical rows, first valid row]. End with the exact L control."""
    require(side in ("D", "H") and n > 0 and suffix > 0 and suffix % 4 == 0, "Bad MLP shard")
    local = geometry(side, n, suffix, "E")["mlp"][0]
    height, offset = geometry(side, n, suffix, "L")["mlp"]
    require(0 <= offset <= height - local, "Invalid L placement")
    # Sweep smaller single launches, including boundaries skipped by the whole-MLP search.
    single = {local, local + 16, local + 64, *range((local // 128 + 1) * 128, height, 128)}
    choices = {((local, h, 0),) for h in single if h < height}
    # Keep all decode rows at the head of block one. Also try common heights on both sides.
    q = suffix // 4
    a, b = local - q, q
    shapes = {(a, b), (q + n, q + n), (q + 64, q + 64), (q + 128, q + 128)}
    if q < 1024:
        shapes.update(((1024 + n, 1024), (1024, 1024)))
    for first, last in shapes:
        if a <= first and b <= last and first + last < height:
            choices.add(((a, first, 0), (b, last, 0)))
    ordered = sorted(choices, key=lambda c: (sum(x[1] for x in c), len(c), c))
    return [[list(block) for block in choice] for choice in ordered] + [[[local, height, offset]]]


def choose(side, n, suffix, first_bad, layers=LAYERS):
    grid = candidates(side, n, suffix)
    require(isinstance(first_bad, dict) and set(first_bad) == set(OPS), "Missing MLP scan")
    for observations in first_bad.values():
        require(
            isinstance(observations, list)
            and len(observations) == len(grid)
            and all(i is None or type(i) is int and 0 <= i < layers for i in observations),
            "Invalid first differing MLP layer",
        )
    stable = all(first_bad[op][-1] is None for op in OPS)
    chosen = {op: grid[first_bad[op].index(None) if stable else -1] for op in OPS}
    saved = {op: grid[-1][0][1] - sum(block[1] for block in choice) for op, choice in chosen.items()}
    return dict(stable=stable, selected=chosen, saved_rows=saved)


def selected(root, trial, side, signature, layers):
    """Rebuild this rank's selection from its completed initial L. Do not read another rank's results."""
    source = trial["scan_index"]
    require(trial["append_arm"] == "E" and source < trial["index"], "No initial L available")
    folder = trial_dir(root, dict(index=source, mode="C"))
    record = json.loads((folder / ("worker.json" if side == "D" else "helper.json")).read_text())
    probe = record["projection_probe"]
    require(
        record["trial_index"] == source
        and record["prefix_sha256"] == signature
        and probe["side"] == side
        and probe["arm"] == "L",
        "Wrong G4E scan source",
    )
    n, suffix = trial["background"], trial["suffix"]
    first_bad = probe["mlp_probe"]["first_bad"]
    return choose(side, n, suffix, first_bad, layers)["selected"]


def trials(plan):
    require(
        plan.get("g3") is True
        and plan.get("g4e") is True
        and plan.get("accuracy_only") is True
        and not any(plan.get(k) for k in ("g31", "g32", "g33", "g34", "g4", "g4r", "g4a", "g4b", "g4c", "g4d"))
        and plan["lengths"] == list(LENGTHS)
        and plan["backgrounds"] == list(BACKGROUNDS)
        and plan["pairs"] == GROUPS
        and plan["frozen_rows"] == g4c_plan.layouts(),
        "Expected the G4E accuracy sweep",
    )
    sequence = []
    for cell, (suffix, n) in enumerate(SHAPES):
        source = len(sequence)
        other = ("B1", "E", "L")
        for group, labels in enumerate((ARMS, other, ARMS[::-1], other[::-1])):
            for arm in labels:
                sequence.append(
                    dict(
                        index=len(sequence),
                        cell=cell,
                        pair=group + 1,
                        background=n,
                        suffix=suffix,
                        mode="B1" if arm == "B1" else "C",
                        append_arm=arm,
                        phase="trace",
                        accuracy_only=True,
                        g4_candidate="OM",
                        g4c_stream=group % 2 + 1,
                        scan_index=source,
                    )
                )
    return sequence
