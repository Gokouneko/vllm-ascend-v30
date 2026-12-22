# SPDX-License-Identifier: Apache-2.0
"""Static membership and a reproducible one-append-at-a-time matrix for G5."""

from __future__ import annotations

import json

from g1_verify import require
from g2_bootstrap import engine
from g2_client import validate_suffix
from g22_plan import cache_salt

groups = engine("groups")


def topology(spec):
    return groups.FixedGroups(spec["devices"], groups.parse_rules(spec["rules"]))


def resolve(pool, trial, actual_tokens):
    """Recompute from the complete scheduler allocation. Never reinterpret a partial chunk."""
    require(actual_tokens == trial["suffix"], "Unexpected or chunked append")
    require(trial["mode"] in ("B1", "C"), "Unknown G5 mode")
    if trial["mode"] == "B1":
        pool = groups.FixedGroups(pool.devices, {actual_tokens: 1})
    route = pool.route(trial["owner"], actual_tokens)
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


def save(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, default=str) + "\n")
    tmp.replace(path)
