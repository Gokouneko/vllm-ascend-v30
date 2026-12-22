# SPDX-License-Identifier: Apache-2.0
"""Compare the logical append K/V pages and full first-step logits, without exporting token IDs."""

from __future__ import annotations

import numpy as np
from g4d_numeric import _arrays
from native_diff import logits_diff, measure


def _pair(store, a, b, shape, dtype):
    # _arrays checks the size and SHA-256 of each file, including when both sides use the same data.
    try:
        return _arrays(store, [(a,), (b,)], shape, dtype)
    except (OSError, ValueError):
        raise ValueError("Missing tensor or invalid size or digest in G5.3 capture") from None


def logits_pair(store, left_sha, right_sha, vocab_size, left_token, right_token):
    """Distinguish a changed greedy winner from a different selection among tied maxima."""
    if type(vocab_size) is not int or vocab_size < 2:
        raise ValueError("Invalid vocabulary size")
    vectors = _pair(store, left_sha, right_sha, (vocab_size,), np.float32)
    result = logits_diff(*vectors)
    for token, vector in zip((left_token, right_token), vectors):
        if type(token) is not int or not 0 <= token < vocab_size or vector[token] != vector.max():
            raise ValueError("Recorded output is not a greedy maximum")
    # Both top1 and first_at contain vocabulary indices.
    del result["top1"], result["first_at"]
    result["output_match"] = left_token == right_token
    return result


def _relative_score(row):
    # A nonzero difference against an all-zero reference has no finite relative error.
    return float("inf") if row["relative_l2"] is None else row["relative_l2"]


def compare(store, left, right, *, layers=28, heads=8, dim=128):
    """Read one pair of BF16 tensors at a time. Peaks are per layer and K/V field."""
    suffix, vocab = left["suffix"], left["vocab_size"]
    if any(
        type(n) is not int or n <= 0 for n in (layers, heads, dim, suffix, vocab, right["suffix"], right["vocab_size"])
    ) or (suffix, vocab) != (right["suffix"], right["vocab_size"]):
        raise ValueError("Invalid or unequal G5.3 dimensions")
    for record in (left, right):
        for field in ("k", "v"):
            if not isinstance(record.get(field), list) or len(record[field]) != layers:
                raise ValueError(f"Incomplete {field} layer list")
    logits = logits_pair(store, left["logits"], right["logits"], vocab, left["reuse_first"], right["reuse_first"])
    changed = []
    for i in range(layers):
        for field in ("k", "v"):
            delta = measure(*_pair(store, left[field][i], right[field][i], (suffix, heads, dim), np.uint16))
            if delta["different_values"]:
                changed.append(dict(layer=i, field=field, **delta))
    return dict(
        first_kv_layer=changed[0]["layer"] if changed else None,
        first_numeric_kv_layer=next((x["layer"] for x in changed if x["different_numeric"]), None),
        changed_kv_tensors=len(changed),
        changed_k_layers=sum(x["field"] == "k" for x in changed),
        changed_v_layers=sum(x["field"] == "v" for x in changed),
        kv_values=2 * layers * suffix * heads * dim,
        different_values=sum(x["different_values"] for x in changed),
        different_numeric=sum(x["different_numeric"] for x in changed),
        worst_relative_l2=max(changed, key=_relative_score, default=None),
        worst_max_abs=max(changed, key=lambda x: x["max_abs"], default=None),
        reuse_logits=logits,
    )
