# SPDX-License-Identifier: Apache-2.0
"""Static membership and a reproducible one-append-at-a-time matrix for G5."""

from __future__ import annotations

import json
import random

from g1_verify import require
from g2_bootstrap import engine
from g2_client import validate_suffix
from g5_sweeps import chunk_stage, phase_sweep
from g22_plan import cache_salt

groups = engine("groups")
WAKE_MATCH = "prompt_then_engine_id"


def topology(spec):
    return groups.FixedGroups(spec["devices"], groups.parse_rules(spec["rules"]))


def resolve(pool, trial, actual_tokens):
    """Recompute from the complete scheduler allocation. Never reinterpret a partial chunk."""
    require(actual_tokens == trial["suffix"], "Unexpected or chunked append")
    require(trial["mode"] in ("B1", "C"), "Unknown G5 mode")
    if trial.get("g539_chunked") and actual_tokens != 8192:
        # The route belongs to the entire append. Each physical chunk inherits its width.
        require(
            trial["chunks"] in (2, 4) and actual_tokens * trial["chunks"] == 8192 and pool.rules == {8192: 4},
            "G5.39 allocation differs from the planned step",
        )
        pool = groups.FixedGroups(pool.devices, {actual_tokens: pool.rules[8192]})
    if "g521_width" in trial:
        # Only fixed-width replays override the static length mapping for each replay.
        if "prefix_phase" in trial:
            from g524_plan import projection_settings
        else:
            from g521_plan import projection_settings

        projection_settings(trial)
        pool = groups.FixedGroups(pool.devices, {actual_tokens: trial["g521_width"]})
    route = pool.route(trial["owner"], actual_tokens)
    if trial["mode"] == "B1" and route.width > 1:
        # Override only the paired control. Unlisted lengths keep the table's actual local route.
        route = groups.FixedGroups(pool.devices, {}).route(trial["owner"], actual_tokens)
    require((trial["mode"] == "C") == (route.width > 1), "Plan and length table disagree")
    return route


def details(route):
    return dict(
        owner=route.owner,
        members=list(route.members),
        order=list(route.order),
        width=route.width,
        suffix=route.tokens,
        shard=route.shard,
    )


def trials(spec):
    pool = topology(spec)
    require(spec["p_device"] >= 0 and spec["p_device"] not in pool.devices, "P needs a separate device")
    if spec.get("g540_load"):
        from g540_plan import sequence

        return sequence(spec)
    if spec.get("g539_chunked"):
        from g539_plan import sequence

        return sequence(spec)
    if spec.get("g538_sweep"):
        from g538_plan import sequence

        return sequence(spec)
    if spec.get("g537_frequency"):
        from g537_plan import sequence

        return sequence(spec)
    if spec.get("g534_control"):
        from g534_plan import sequence

        return sequence(spec)
    if chunk_stage(spec):
        from g526_plan import sequence

        return sequence(spec)
    if phase_sweep(spec):
        from g524_plan import sequence

        return sequence(spec)
    if spec.get("g523"):
        from g523_plan import sequence

        return sequence(spec)
    if spec.get("g521"):
        from g521_plan import sequence

        return sequence(spec)
    if spec.get("g532_confirm"):
        from g532_plan import sequence

        return sequence(spec)
    if spec.get("g531_trigger"):
        from g531_plan import sequence

        return sequence(spec)
    if spec.get("g520"):
        from g520_plan import sequence

        return sequence(spec)
    if spec.get("g518"):
        from g518_plan import sequence

        return sequence(spec)
    if spec.get("g517"):
        from g517_plan import sequence

        return sequence(spec)
    if spec.get("g514") or spec.get("g515"):
        from g514_plan import sequence

        return sequence(spec)
    if spec.get("g513") or spec.get("g516"):
        from g513_plan import sequence

        return sequence(spec)
    if spec.get("g510") or spec.get("g511") or spec.get("g512"):
        from g510_plan import sequence

        return sequence(spec)
    if spec.get("g59"):
        from g59_plan import sequence

        return sequence(spec)
    if spec.get("g58"):
        from g58_plan import sequence

        return sequence(spec)
    if spec.get("g57"):
        from g57_plan import sequence

        return sequence(spec)
    if spec.get("g56"):
        from g56_plan import sequence

        return sequence(spec)
    if spec.get("g55"):
        from g55_plan import sequence

        return sequence(spec)
    if spec.get("g54"):
        from g54_plan import sequence

        return sequence(spec)
    if spec.get("g53"):
        from g53_plan import sequence

        return sequence(spec)
    result = []
    for owner in spec["owners"]:
        for suffix in spec["lengths"]:
            validate_suffix(suffix, "G5")
            width = pool.route(owner, suffix).width
            for mode in ("B1", "C") if width > 1 else ("B1",):
                i = len(result)
                result.append(dict(index=i, owner=owner, suffix=suffix, mode=mode, port=spec["link_port"] + i))
    keys = {(t["owner"], t["suffix"], t["mode"]) for t in result}
    require(result and len(keys) == len(result), "Choose distinct owners and suffixes")
    return result


def trial_dir(root, trial):
    return root / f"{trial['index']:03d}-d{trial['owner']}-u{trial['suffix']}-{trial['mode']}"


def wake_id(spec, trial, device):
    return f"g5-{cache_salt(spec['nonce'], trial['index'])[:20]}-d{device}"


def wake_prompt(ticket):
    """Preserve the original 256-token client input even when the engine rewrites the HTTP ID."""
    rng = random.Random(ticket)
    return [rng.randrange(1000, 30000) for _ in range(256)]


def save(path, data, *, compact=False):
    tmp = path.with_suffix(".tmp")
    options = {"separators": (",", ":")} if compact else {"indent": 2}
    tmp.write_text(json.dumps(data, default=str, **options) + "\n")
    tmp.replace(path)
