# SPDX-License-Identifier: Apache-2.0
"""Locate the mixed decode in verified G5.1 background streams without assuming runner order."""

from __future__ import annotations

from g1_verify import require
from review_g3 import _possible


def candidates(worker, turns, stream):
    """Return every zero-based runner slot and output index compatible with a complete assignment."""
    rows = turns["bg"]
    n = len(rows)
    require(type(stream) is int and 0 <= stream < n, "Invalid G5.1 background stream")
    lengths, ids, top = worker["decode_lengths"], worker["decode_ids"], worker["top1"]
    require(
        len(lengths) == len(ids) == n and len(top) == n + 1 and all(type(v) is int for v in lengths + ids + top),
        "Wrong mixed decode or append sampler rows",
    )
    send = turns["append"]["send_ns"]
    edges = []
    for i, row in enumerate(rows):
        prompt = row["prompt_tokens"]
        require(row.get("index", i) == i and prompt == len(row["prompt_ids"]) > 0, "Invalid background history")
        tokens = row["prompt_ids"] + row["output_ids"]
        before = sum(count for timestamp, count in row["chunks"] if timestamp < send)
        edges.append(
            [
                slot
                for slot, length in enumerate(lengths)
                if prompt + before <= length < len(tokens)
                and (tokens[length - 1], tokens[length]) == (ids[slot], top[slot])
            ]
        )

    # A locally matching token pair can consume another stream's only possible slot.
    options = [
        dict(slot=slot, position=lengths[slot] - rows[stream]["prompt_tokens"])
        for slot in edges[stream]
        if _possible(edges, stream, slot)
    ]
    require(options, "No complete matching for the mixed decode rows")
    return options


def relation(options, position):
    """Classify the first differing output relative to every viable mixed decode position."""
    require(options and type(position) is int and position >= 0, "Missing mixed positions or invalid divergence")
    orders = set()
    for option in options:
        mixed = option["position"]
        require(type(mixed) is int and mixed >= 0, "Invalid mixed position")
        orders.add("before" if position < mixed else "at" if position == mixed else "after")
    return orders.pop() if len(orders) == 1 else "ambiguous"
