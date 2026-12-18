# SPDX-License-Identifier: Apache-2.0
"""Compare globally aligned BF16 activations and full FP32 logits on CPU."""

from __future__ import annotations

import math

import numpy as np


def _chunks(ref, actual):
    # C order preserves logical token coordinates even for strided or mmap-backed inputs.
    return np.nditer([ref, actual], flags=["external_loop", "buffered"], order="C", buffersize=1 << 18)


def _finite_bits(x):
    if x.dtype == np.uint16:
        if np.any((x & 0x7F80) == 0x7F80):
            raise ValueError("Non-finite BF16 activation")
        return x
    if not np.isfinite(x).all():
        raise ValueError("Non-finite FP32 output")
    return x.view(np.uint32)


def _expand(x):
    # The raw BF16 word occupies the high half of an IEEE FP32 value.
    return (x.astype(np.uint32) << 16).view(np.float32) if x.dtype == np.uint16 else x


def measure(ref, actual):
    """Count bitwise and numeric differences separately and accumulate norms in FP64."""
    if (
        not isinstance(ref, np.ndarray)
        or not isinstance(actual, np.ndarray)
        or not ref.ndim
        or not ref.size
        or ref.shape != actual.shape
        or ref.dtype != actual.dtype
        or ref.dtype not in (np.uint16, np.float32)
    ):
        raise ValueError("Expected matching nonempty BF16 words or FP32 arrays")

    bits = offset = 0
    first = None
    for x, y in _chunks(ref, actual):
        changed = _finite_bits(x) != _finite_bits(y)
        bits += int(np.count_nonzero(changed))
        if first is None and bits:
            first = [int(i) for i in np.unravel_index(offset + changed.argmax(), ref.shape)]
        offset += x.size

    numeric = 0
    peak = error = norm = 0.0
    # Avoid any floating-point expansion for identical observations.
    if bits:
        for x, y in _chunks(ref, actual):
            base = _expand(x)
            delta = np.subtract(base, _expand(y), dtype=np.float64)
            numeric += int(np.count_nonzero(delta))
            np.abs(delta, out=delta)
            peak = max(peak, float(delta.max()))
            error += float(np.square(delta, out=delta).sum())
            norm += float(np.square(base, dtype=np.float64).sum())
    return dict(
        values=int(ref.size),
        different_values=bits,
        different_numeric=numeric,
        max_abs=peak,
        relative_l2=math.sqrt(error / norm) if norm else (None if error else 0.0),
        first_at=first,
    )


def logits_diff(ref, actual):
    """Compare entire vocabulary vectors and report each greedy winner and lead."""
    if not isinstance(ref, np.ndarray) or ref.ndim != 1 or ref.dtype != np.float32 or ref.size < 2:
        raise ValueError("Expected full one-dimensional FP32 logits with at least two entries")
    result = measure(ref, actual)
    top1 = [int(x.argmax()) for x in (ref, actual)]
    margin = []
    for x in (ref, actual):
        second, best = np.partition(x, -2)[-2:]
        margin.append(float(best) - float(second))
    return dict(result, top1=top1, top1_match=top1[0] == top1[1], margin=margin)
