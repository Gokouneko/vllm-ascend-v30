# SPDX-License-Identifier: Apache-2.0
"""Freeze one compact projection geometry per shape, rank and operator after the first F trial."""

from __future__ import annotations

import json

from g1_verify import LAYERS, require
from g4_plan import BACKGROUNDS, LENGTHS, SHAPES
from g4a_plan import GROUPS
from g22_plan import trial_dir

OPS = ("qkv", "o", "mlp")
ORDER = ("F", "B1", "L")


def trials(plan):
    require(
        plan.get("g3") is True
        and plan.get("g4b") is True
        and plan.get("accuracy_only") is True
        and not any(plan.get(k) for k in ("g31", "g32", "g33", "g34", "g4", "g4r", "g4a"))
        and plan["lengths"] == list(LENGTHS)
        and plan["backgrounds"] == list(BACKGROUNDS)
        and plan["pairs"] == GROUPS,
        "Invalid G4B accuracy sweep",
    )
    sequence = []
    for cell, (suffix, n) in enumerate(SHAPES):
        source = len(sequence)
        for group, labels in enumerate((ORDER, ORDER[::-1]), 1):
            for label in labels:
                sequence.append(
                    dict(
                        index=len(sequence),
                        cell=cell,
                        pair=group,
                        background=n,
                        suffix=suffix,
                        mode="B1" if label == "B1" else "C",
                        phase="trace",
                        accuracy_only=True,
                        append_arm=label,
                        g4_candidate="OM",
                        search_index=source,
                    )
                )
    return sequence


def candidates(side, n, suffix):
    """A bounded grid. Do not assume that a passing height implies any larger height will pass."""
    require(side in ("D", "H") and n > 0 and suffix > 0 and suffix % 2 == 0, "Bad G4B shard")
    half, full = suffix // 2, n + suffix
    rows = half + n if side == "D" else half
    heights = {
        rows,
        half + n,
        rows + 16,
        rows + 64,
        rows + 128,
        rows + 256,
        rows + 512,
        (rows // 128 + 1) * 128,
        half + half // 2 + n,
    }
    grid = {(height, 0) for height in heights if rows <= height < full}
    if side == "H":
        # Also try preserving the end of the buffer for two decoder-like heights.
        grid.update((height, height - half) for height in (half + n, half + half // 2 + n) if height < full)
    return sorted(grid) + [(full, full - rows if side == "H" else 0)]


def choose(side, n, suffix, search, layers=LAYERS):
    grid = candidates(side, n, suffix)
    require(set(search) == set(OPS), "Incomplete G4B search")
    for gaps in search.values():
        require(
            isinstance(gaps, list)
            and len(gaps) == len(grid)
            and all(v is None or type(v) is int and 0 <= v < layers for v in gaps),
            "Invalid first difference in G4B search",
        )
    stable = all(search[op][-1] is None for op in OPS)
    selected = {op: list(grid[search[op].index(None) if stable else -1]) for op in OPS}
    return dict(
        stable=stable,
        baseline=list(grid[-1]),
        chosen=selected,
        saved_rows={op: grid[-1][0] - selected[op][0] for op in OPS},
    )


def geometry(root, trial, side, signature, layers):
    """Read only this rank's completed F receipt. The other rank never chooses this rank's heights."""
    n, suffix = trial["background"], trial["suffix"]
    if trial["append_arm"] == "F":
        return {op: list(candidates(side, n, suffix)[-1]) for op in OPS}
    source = trial["search_index"]
    require(trial["append_arm"] == "L" and source < trial["index"], "Missing earlier F trial")
    folder = trial_dir(root, dict(index=source, mode="C"))
    record = json.loads((folder / ("worker.json" if side == "D" else "helper.json")).read_text())
    probe = record["projection_probe"]
    require(
        record["trial_index"] == source
        and record["prefix_sha256"] == signature
        and probe["side"] == side
        and probe["arm"] == "F"
        and probe["padded"]["qkv"]
        == [*candidates(side, n, suffix)[-1], suffix // 2 + (n if side == "D" else 0), layers],
        "Wrong G4B search source",
    )
    return choose(side, n, suffix, probe["search"], layers)["chosen"]
