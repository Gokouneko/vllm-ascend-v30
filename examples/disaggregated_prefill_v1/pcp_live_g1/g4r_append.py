# SPDX-License-Identifier: Apache-2.0
"""Compare append cache halves at the same logical positions, independently of the decode controls."""

from __future__ import annotations

from itertools import combinations

from g1_verify import LAYERS, require

KV = ("d_k", "d_v", "h_k", "h_v")


def check_append(state):
    require(set(state) == {*KV, "last_hidden"}, "Missing or unknown append evidence")
    hashes = [state["last_hidden"]]
    for key in KV:
        values = state[key]
        require(isinstance(values, list) and len(values) == LAYERS, "Missing append layers")
        hashes.extend(values)
    require(
        all(isinstance(h, str) and len(h) == 64 and bytes.fromhex(h).hex() == h for h in hashes),
        "Invalid append state fingerprint",
    )


def _first(a, b):
    require(len(a) == len(b), "Unexpected append comparison length")
    return next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), None)


def _compare(a, b):
    # Worker/turn validation has already checked the prefix hash and actual prompt in both runs.
    left, right = a["turns"], b["turns"]
    result = dict(pairs=[r["summary"]["pair"] for r in (a, b)])
    if left["append"]["prompt_ids"] != right["append"]["prompt_ids"]:
        return dict(**result, excluded="different_append")
    x, y = a["trace"]["append_state"], b["trace"]["append_state"]
    diff = {k: _first(x[k], y[k]) for k in KV}
    reuse = left["reuse"]["prompt_ids"] == right["reuse"]["prompt_ids"]
    return dict(
        **result,
        first_kv_layer=diff,
        last_hidden_changed=x["last_hidden"] != y["last_hidden"],
        first_output=_first(left["append"]["output_ids"], right["append"]["output_ids"]),
        first_reuse_output=_first(left["reuse"]["output_ids"], right["reuse"]["output_ids"])
        if reuse
        else "different_input",
    )


def _summary(pairs):
    compared = [_compare(a, b) for a, b in pairs]
    aligned = [p for p in compared if "excluded" not in p]
    matched = [
        p
        for p in aligned
        if all(layer is None for layer in p["first_kv_layer"].values())
        and not p["last_hidden_changed"]
        and p["first_output"] is None
        and p["first_reuse_output"] is None
    ]
    return dict(
        comparisons=len(compared),
        aligned=len(aligned),
        matched=len(matched),
        differences=[p for p in compared if p not in matched],
    )


def append_summary(trace):
    native, candidate = zip(*trace)
    result = dict(
        paired=_summary(trace),
        native_repeat=_summary(combinations(native, 2)),
        candidate_repeat=_summary(combinations(candidate, 2)),
    )
    result["complete_match"] = all(c["comparisons"] == c["matched"] for c in result.values())
    return result
