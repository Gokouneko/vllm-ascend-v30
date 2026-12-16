# SPDX-License-Identifier: Apache-2.0
"""Compare the G1.2 projection matrix and check selected rows against CPU FP64."""

from __future__ import annotations

import numpy as np
import torch
from g1_split import G1
from g11_metrics import _measure
from g11_reference import _error

PAIRS = (
    ("native", "A"),
    ("A", "A2"),
    ("A", "B"),
    ("A", "C"),
    ("A", "D"),
    ("B", "C"),
    ("B", "D"),
    ("C", "D"),
)


def _bits(tensor, shape, name):
    if (
        not isinstance(tensor, torch.Tensor)
        or tensor.device.type != "cpu"
        or tensor.dtype != torch.bfloat16
        or tensor.shape != shape
    ):
        raise ValueError(f"Expected CPU BF16 {name} of shape {shape}")
    words = tensor.detach().view(torch.int16).numpy().view(np.uint16)
    if np.any((words & 0x7F80) == 0x7F80):
        raise ValueError(f"Non-finite {name}")
    return words


def _half(left, right, start, block):
    # Reuse the page-wise BF16 reductions. Projection coordinates are [position, output column].
    result = _measure(left[:, None, :], right[:, None, :], start, block)
    for name in ("first_at", "max_at"):
        if result[name] is not None:
            result[name] = [result[name][0], result[name][2]]
    count = result["different_values"]
    first_numeric = result["first_at"]
    zeros = 0
    if count:
        different = left != right
        # Among unequal finite BF16 words only +0 and -0 have equal values.
        signed = different & ((left | right) == 0x8000)
        zeros = int(np.count_nonzero(signed))
        if count == zeros:
            first_numeric = None
        elif zeros:
            row, col = np.unravel_index((different & ~signed).argmax(), left.shape)
            first_numeric = [start + int(row), int(col)]
    result.update(signed_zero_differences=zeros, signed_zero_only=0 < zeros == count, first_numeric_at=first_numeric)
    return result


def _pattern(comparisons, side):
    changes = [k for k in ("B", "C", "D") if comparisons[f"A_vs_{k}"][side]["different_values"]]
    if not changes:
        return "all_equal"
    if all(comparisons[f"A_vs_{k}"][side]["signed_zero_only"] for k in changes):
        return "signed_zero_only"
    if changes == ["B", "C"] and not comparisons["B_vs_C"][side]["different_values"]:
        return "split_diff_padding_matches"
    if len(changes) == 1:
        return {"B": "view_only", "C": "clone_only", "D": "padding_only"}[changes[0]]
    return "mixed"


def _reference(outputs, x, weight, bias, comparisons, layout):
    positions = {
        layout.prefix,
        min(layout.prefix + 3, layout.middle - 1),
        layout.middle - 1,
        layout.middle,
        layout.end - 1,
    }
    for halves in comparisons.values():
        for metrics in halves.values():
            for key in ("first_at", "first_numeric_at", "max_at"):
                if metrics[key] is not None:
                    positions.add(metrics[key][0])
    positions = sorted(positions)
    indices = [position - layout.prefix for position in positions]

    def expand(words):
        return (words.astype(np.uint32) << 16).view(np.float32)

    # BF16 expands exactly to FP32. Accumulate X @ W.T and add the applied bias in FP64.
    expected = np.einsum("ri,oi->ro", expand(x[indices]), expand(weight), dtype=np.float64)
    if bias is not None:
        expected += expand(bias)
    samples = {k: expand(v[indices]) for k, v in outputs.items()}
    return [
        dict(abs_position=p, errors={name: _error(t[i], expected[i]) for name, t in samples.items()})
        for i, p in enumerate(positions)
    ]


def summarize(outputs, x, weight, bias, layout=G1):
    """Require stable full projections on both halves before interpreting any split result."""
    if set(outputs) != {"native", "A", "B", "C", "D", "A2"}:
        raise ValueError("Expected native, A, B, C, D and A2 projection outputs")
    shape = (2 * layout.half, layout.hidden)
    bits = {name: _bits(value, shape, name) for name, value in outputs.items()}
    x = _bits(x, shape, "input")
    weight = _bits(weight, (layout.hidden, layout.hidden), "weight")
    if bias is not None:
        bias = _bits(bias, (layout.hidden,), "bias")

    comparisons = {}
    for left, right in PAIRS:
        comparisons[f"{left}_vs_{right}"] = {
            side: _half(bits[left][part], bits[right][part], start, layout.block)
            for side, start, part in (
                ("D", layout.prefix, slice(None, layout.half)),
                ("H", layout.middle, slice(layout.half, None)),
            )
        }
    if any(m["different_values"] for pair in ("native_vs_A", "A_vs_A2") for m in comparisons[pair].values()):
        status = "G12_INVALID"
        findings = dict.fromkeys(("D", "H"), "invalid_baseline")
    else:
        findings = {side: _pattern(comparisons, side) for side in ("D", "H")}
        status = "G12_MATCH" if all(v == "all_equal" for v in findings.values()) else "G12_DIFF"
    return dict(
        status=status,
        comparisons=comparisons,
        findings=findings,
        reference=_reference(bits, x, weight, bias, comparisons, layout),
    )
