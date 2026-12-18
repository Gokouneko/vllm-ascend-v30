# SPDX-License-Identifier: Apache-2.0
"""Compare real mixed-step append tensors using the native PCP numerical definitions."""

from __future__ import annotations

import hashlib
import math

import numpy as np
from native_diff import logits_diff, measure


def _sha(value):
    if not isinstance(value, str) or len(value) != 64 or bytes.fromhex(value).hex() != value:
        raise ValueError("Invalid append SHA-256")
    return value


def _arrays(store, signatures, shape, dtype=np.uint16):
    """Deduplicate reads within one tensor pair. Joined cache arrays follow D then H logical order."""
    parts = {}
    joined = {}
    for group in signatures:
        for signature in group:
            _sha(signature)
        if group in joined:
            continue
        for signature in group:
            if signature in parts:
                continue
            path = store / f"{signature}.bin"
            if path.stat().st_size != math.prod(shape) * np.dtype(dtype).itemsize:
                raise ValueError(f"Wrong append tensor size: {path}")
            data = np.memmap(path, dtype=dtype, mode="r", shape=shape)
            if hashlib.sha256(data).hexdigest() != signature:
                raise ValueError(f"Append digest mismatch: {path}")
            parts[signature] = data
        joined[group] = parts[group[0]] if len(group) == 1 else np.concatenate([parts[k] for k in group])
    return tuple(joined[group] for group in signatures)


def compare(store, reference, candidate, *, layers=28, heads=8, dim=128, hidden=2048):
    """Measure each new suffix in logical order, holding at most one pair of full K or V tensors."""
    workers = (reference, candidate)
    for field in ("prompt_sha256", "prefix_sha256"):
        if _sha(reference[field]) != _sha(candidate[field]):
            raise ValueError(f"Different {field}")
    suffix, vocab = reference["suffix"], reference["vocab_size"]
    if (
        any(type(n) is not int or n <= 0 for n in (layers, heads, dim, hidden, suffix, vocab))
        or suffix % 2
        or vocab < 2
        or type(candidate["suffix"]) is not int
        or type(candidate["vocab_size"]) is not int
        or (candidate["suffix"], candidate["vocab_size"]) != (suffix, vocab)
    ):
        raise ValueError("Invalid or inconsistent append dimensions")
    states = [w["g4"]["append_state"] for w in workers]
    for state in states:
        for key in ("d_k", "h_k", "d_v", "h_v"):
            if not isinstance(state[key], list) or len(state[key]) != layers:
                raise ValueError(f"Incomplete {key} layer list")

    # The native metrics reject non-finite values even for identical tensors.
    vectors = _arrays(store, [(w["append_logits_sha256"],) for w in workers], (vocab,), np.float32)
    logits = logits_diff(*vectors)
    for worker, vector in zip(workers, vectors):
        ids = worker["top1"]
        if not isinstance(ids, list) or not ids or type(ids[-1]) is not int or not 0 <= ids[-1] < vocab:
            raise ValueError("Invalid append token")
        if vector[ids[-1]] != vector.max():
            raise ValueError("Append token is not a logits maximum")
    last = measure(*_arrays(store, [(s["last_hidden"],) for s in states], (hidden,)))
    counts = [0, 0]
    kv = {}
    for i in range(layers):
        for field in ("k", "v"):
            halves = [(s[f"d_{field}"][i], s[f"h_{field}"][i]) for s in states]
            for side in (0, 1):
                counts[side] += halves[0][side] != halves[1][side]
            kv[f"layer_{i}_{field}"] = measure(*_arrays(store, halves, (suffix // 2, heads, dim)))
    return dict(logits=logits, hidden=last, kv=kv, d_kv_changed=counts[0], h_kv_changed=counts[1])


def compact(result):
    """Keep the most divergent K/V vector, using the same zero-reference rule as native_verify."""
    kv = result["kv"]
    worst = max(kv, key=lambda k: kv[k]["relative_l2"] if kv[k]["relative_l2"] is not None else float("inf"))
    return dict(
        logits=result["logits"],
        hidden=result["hidden"],
        d_kv_changed=result["d_kv_changed"],
        h_kv_changed=result["h_kv_changed"],
        kv_changed=sum(bool(row["different_values"]) for row in kv.values()),
        kv_peak_relative_l2_tensor=worst,
        kv_peak=kv[worst],
    )
