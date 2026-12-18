# SPDX-License-Identifier: Apache-2.0
"""Validate append projection receipts and compare logical shards without exporting fingerprints."""

from __future__ import annotations

from collections import Counter
from itertools import combinations

from g1_verify import LAYERS, require

STAGES = ("qkv_in", "qkv_out", "o_in", "o_out", "mlp_in", "mlp_out", "next_qkv_in", "next_qkv_out")


def check_probe(record, side, arm, n, suffix):
    """Bind each projection receipt to its planned rank, variant and native row range."""
    require(type(n) is int and n > 0 and type(suffix) is int and suffix > 0 and suffix % 2 == 0, "Invalid append shape")
    require(
        (side == "B1" and arm == "B1") or (side in ("D", "H") and arm in ("R", "Q", "F")),
        "Invalid G4A rank or arm",
    )
    half = suffix // 2
    offset, rows = (n + half, half) if side == "H" else (0, n + half)
    names = {"qkv"} if arm in ("Q", "F") else set()
    if arm == "F" and side == "H":
        names.update(("o", "mlp"))
    expected = [n + suffix, offset, rows, LAYERS]
    check_receipt(record, side, arm, dict.fromkeys(names, expected))


def check_receipt(record, side, arm, expected, *, capture=True):
    keys = {"side", "arm", "padded"}
    if capture:
        keys.add("stages")
    require(
        set(record) == keys and record["side"] == side and record["arm"] == arm,
        "Wrong projection receipt",
    )
    require(
        record["padded"] == expected and all(type(value) is int for row in record["padded"].values() for value in row),
        "Incorrect projection padding or layer count",
    )
    if not capture:
        return
    stages = record["stages"]
    require(set(stages) == ({"D", "H"} if side == "B1" else {side}), "Unexpected projection shard")
    for data in stages.values():
        require(set(data) == set(STAGES), "Missing or unknown projection stages")
        require(
            all(isinstance(h, str) and len(h) == 64 and bytes.fromhex(h).hex() == h for h in data.values()),
            "Invalid projection fingerprint",
        )


def _first_observed(stages, cache):
    """Order by logical data dependency. Group simultaneous K and V differences in a single branch."""
    if stages and stages[0] in ("qkv_in", "qkv_out"):
        return stages[0]
    if 0 in cache.values():
        return "kv0"
    if stages:
        return stages[0]
    return "kv1" if 1 in cache.values() else "deeper_kv"


def _shard(pairs, side):
    # K/V are read back from the completed cache. Keep them separate from the live QKV projection.
    matched = dict.fromkeys(STAGES, 0)
    matched.update(k0=0, v0=0, k1=0, v1=0)
    first_observed, first_stage, first_kv = Counter(), Counter(), {"k": Counter(), "v": Counter()}
    identical = 0
    for a, b in pairs:
        diff = []
        for key in STAGES:
            if a["stages"][side][key] == b["stages"][side][key]:
                matched[key] += 1
            else:
                diff.append(key)
        if diff:
            first_stage[diff[0]] += 1
        cache = {}
        for field in first_kv:
            key = f"{side.lower()}_{field}"
            x, y = (r["trace"]["append_state"][key] for r in (a, b))
            for layer in (0, 1):
                matched[f"{field}{layer}"] += x[layer] == y[layer]
            first = next((i for i in range(LAYERS) if x[i] != y[i]), None)
            if first is not None:
                first_kv[field][str(first)] += 1
                cache[field] = first
        if diff or cache:
            first_observed[_first_observed(diff, cache)] += 1
        else:
            identical += 1
    return dict(
        matched=identical,
        stage_matches=matched,
        first_observed=first_observed,
        first_stage=first_stage,
        first_kv_layer=first_kv,
    )


def _summary(pairs):
    pairs = list(pairs)
    aligned = [(a, b) for a, b in pairs if a["turns"]["append"]["prompt_ids"] == b["turns"]["append"]["prompt_ids"]]
    hidden = sum(
        a["trace"]["append_state"]["last_hidden"] == b["trace"]["append_state"]["last_hidden"] for a, b in aligned
    )
    return dict(
        comparisons=len(pairs),
        aligned=len(aligned),
        last_hidden_matched=hidden,
        D=_shard(aligned, "D"),
        H=_shard(aligned, "H"),
    )


def compare_probes(pairs):
    """Summarize paired runs and their within-path controls, which reuse those same observations."""
    pairs = list(pairs)
    require(pairs, "Missing paired observations")
    native, candidate = zip(*pairs)
    result = dict(
        paired=_summary(pairs),
        native_repeat=_summary(combinations(native, 2)),
        candidate_repeat=_summary(combinations(candidate, 2)),
    )
    result["complete_match"] = all(
        d["comparisons"] == d["aligned"] == d["D"]["matched"] == d["H"]["matched"] == d["last_hidden_matched"]
        for d in result.values()
    )
    result["repeat_pairs_independent"] = False
    return result
