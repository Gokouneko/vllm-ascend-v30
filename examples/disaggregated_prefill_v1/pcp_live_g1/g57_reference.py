# SPDX-License-Identifier: Apache-2.0
"""Check disputed BF16 projection values against FP64 dot products, returning aggregate counts only."""

from __future__ import annotations

import numpy as np

MAX_CHECKED = 32768
_BLOCK_WORDS = 262144


def _blocks(matrix):
    rows = max(1, _BLOCK_WORDS // matrix.shape[1])
    for start in range(0, len(matrix), rows):
        yield slice(start, start + rows)


def _validate(matrix):
    if not isinstance(matrix, np.ndarray) or matrix.dtype != np.uint16 or matrix.ndim != 2 or not matrix.size:
        raise ValueError("Expected nonempty CPU uint16 BF16 matrices")
    for block in _blocks(matrix):
        if np.any((matrix[block] & 0x7F80) == 0x7F80):
            raise ValueError("Non-finite BF16 input or output")


def _differences(native, triton):
    """Select the middle rank in each equal-width bin of the row-major disagreement list."""
    total = sum(int(np.count_nonzero(native[b] != triton[b])) for b in _blocks(native))
    count = min(total, MAX_CHECKED)
    if not count:
        return 0, np.empty(0, dtype=np.int64)
    ranks = (2 * np.arange(count, dtype=np.int64) + 1) * total // (2 * count)
    indices = np.empty(count, dtype=np.int64)
    offset = first = 0
    for b in _blocks(native):
        local = np.flatnonzero(native[b] != triton[b])
        stop = int(np.searchsorted(ranks, offset + len(local)))
        indices[first:stop] = b.start * native.shape[1] + local[ranks[first:stop] - offset]
        first = stop
        offset += len(local)
    if first != count or offset != total:
        raise ValueError("Inconsistent G5.7 difference count")
    return total, indices


def _expand(words):
    return (words.astype(np.uint32) << 16).view(np.float32).astype(np.float64)


def _round_bf16(values):
    """Round FP64 directly, avoiding a second rounding at BF16 midpoints via FP32."""
    if not np.isfinite(values).all():
        raise ValueError("Non-finite FP64 reference")
    # BF16 has eight significant bits and a minimum subnormal spacing of 2**-133.
    step = np.maximum(np.frexp(values)[1] - 8, -133)
    rounded = np.ldexp(np.rint(np.ldexp(values, -step)), step)
    if np.any(np.abs(rounded) >= 2.0**128):
        raise ValueError("Reference overflows finite BF16")
    return rounded


def compare_reference(x, weight, native, triton):
    """Compare bias-free X @ W.T at disagreements. Both signed zeros match a rounded zero."""
    for matrix in (x, weight, native, triton):
        _validate(matrix)
    if x.shape[1] != weight.shape[1] or native.shape != (len(x), len(weight)) or triton.shape != native.shape:
        raise ValueError("Expected X[M,K], W[N,K] and outputs [M,N]")
    total, indices = _differences(native, triton)
    counts = dict(native_only=0, triton_only=0, both=0, neither=0)
    batch = max(1, _BLOCK_WORDS // x.shape[1])
    for start in range(0, len(indices), batch):
        rows, cols = np.divmod(indices[start : start + batch], native.shape[1])
        dots = np.einsum("ik,ik->i", _expand(x[rows]), _expand(weight[cols]), dtype=np.float64)
        reference = _round_bf16(dots)
        a = _expand(native[rows, cols]) == reference
        b = _expand(triton[rows, cols]) == reference
        counts["native_only"] += int(np.count_nonzero(a & ~b))
        counts["triton_only"] += int(np.count_nonzero(~a & b))
        counts["both"] += int(np.count_nonzero(a & b))
        counts["neither"] += int(np.count_nonzero(~a & ~b))
    if sum(counts.values()) != len(indices):
        raise ValueError("Inconsistent G5.7 FP64 reference counts")
    return dict(different=total, checked=len(indices), **counts)
