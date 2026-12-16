# SPDX-License-Identifier: Apache-2.0
"""Compare layer-zero attention outputs from a single G1.1 replay on CPU."""

from __future__ import annotations

import numpy as np
import torch
from g1_split import G1

PAIRS = (
    ("native", "A"),
    ("A", "A2"),
    ("A", "B"),
    ("C1", "C2"),
    ("A", "C1"),
    ("B", "C2"),
    ("A", "C2"),
)


def _words(outputs, layout):
    if set(outputs) != {"native", "A", "A2", "B", "C1", "C2"}:
        raise ValueError("Expected native, A, A2, B, C1 and C2 attention outputs")
    arrays = {}
    shape = None
    for name, x in outputs.items():
        if not isinstance(x, torch.Tensor) or x.device.type != "cpu" or x.dtype != torch.bfloat16:
            raise ValueError(f"{name} must be a CPU BF16 tensor")
        if shape is None:
            shape = x.shape
        if (
            x.shape != shape
            or x.ndim != 3
            or x.shape[0] != 2 * layout.half
            or x.shape[1] == 0
            or x.shape[1] % layout.kv_heads
            or x.shape[2] != layout.dim
        ):
            raise ValueError(f"Inconsistent TND attention shape for {name}: {tuple(x.shape)}")
        bits = x.detach().view(torch.int16).numpy().view(np.uint16)
        # An all-ones exponent denotes NaN or infinity, including in two identical runs.
        if np.any((bits & 0x7F80) == 0x7F80):
            raise ValueError(f"Non-finite attention output in {name}")
        arrays[name] = bits
    return arrays


def _measure(left, right, start, block):
    """Use exact BF16 bits for differences, including signed zero, and FP64 for norms."""
    different = left != right
    count = int(np.count_nonzero(different))
    first = None
    if count:
        t, h, d = np.unravel_index(different.argmax(), left.shape)
        first = [start + int(t), int(h), int(d)]

    peak = 0.0
    peak_at = None
    error, reference = np.zeros((2, len(left)), dtype=np.float64)
    # Expand at most one page at a time. BF16 stores the high 16 bits of FP32.
    if count:
        for offset in range(0, len(left), block):
            page = slice(offset, offset + block)
            x, y = ((z[page].astype(np.uint32) << 16).view(np.float32) for z in (left, right))
            delta = np.subtract(x, y, dtype=np.float64)
            np.square(delta, out=delta)
            error[page] = delta.sum(axis=(1, 2))
            reference[page] = np.square(x, dtype=np.float64).sum(axis=(1, 2))
            index = delta.argmax()
            if delta.flat[index] > peak:
                peak = float(delta.flat[index])
                t, h, d = np.unravel_index(index, delta.shape)
                peak_at = [start + offset + int(t), int(h), int(d)]

    def relative_l2(region):
        err, norm = error[region].sum(), reference[region].sum()
        return float(np.sqrt(err / norm)) if norm else (None if err else 0.0)

    return dict(
        absolute_start=start,
        values=int(left.size),
        different_values=count,
        different_positions=int(np.count_nonzero(different.any(axis=(1, 2)))),
        first_abs_position=first[0] if first is not None else None,
        first_at=first,
        max_abs=peak**0.5,
        max_at=peak_at,
        relative_l2=relative_l2(slice(None)),
        first_block_l2=relative_l2(slice(block)),
        interior_l2=relative_l2(slice(block, -block)) if len(left) > 2 * block else None,
        last_block_l2=relative_l2(slice(-block, None)),
    )


def _pattern(comparisons, side):
    """Describe observed bit differences without claiming a specific kernel fault."""
    changed = {pair for pair, halves in comparisons.items() if halves[side]["different_values"]}
    if not changed:
        return "all_equal"
    if changed == {"A_vs_B", "C1_vs_C2", "A_vs_C2"}:
        return "split_only"
    if changed == {"A_vs_C1", "B_vs_C2", "A_vs_C2"}:
        return "layout_only"
    if changed == {"C1_vs_C2", "B_vs_C2", "A_vs_C2"}:
        return "packed_split_only"
    return "mixed"


def summarize(outputs, layout=G1):
    """Require native == A == A2 on both halves before interpreting the replay matrix."""
    bits = _words(outputs, layout)
    comparisons = {}
    for left, right in PAIRS:
        comparisons[f"{left}_vs_{right}"] = {
            side: _measure(bits[left][s], bits[right][s], start, layout.block)
            for side, start, s in (
                ("D", layout.prefix, slice(None, layout.half)),
                ("H", layout.middle, slice(layout.half, None)),
            )
        }
    if any(m["different_values"] for pair in ("native_vs_A", "A_vs_A2") for m in comparisons[pair].values()):
        findings = dict.fromkeys(("D", "H"), "invalid_baseline")
        status = "G11_INVALID"
    else:
        findings = {side: _pattern(comparisons, side) for side in ("D", "H")}
        status = "G11_MATCH" if all(v == "all_equal" for v in findings.values()) else "G11_DIFF"
    return dict(status=status, comparisons=comparisons, findings=findings)
