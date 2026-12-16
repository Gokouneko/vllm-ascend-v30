# SPDX-License-Identifier: Apache-2.0
"""Independent CPU float64 attention for a few rows of the layer-0 FIA replay."""

from __future__ import annotations

import math

import numpy as np
import torch
from g1_split import G1


def _rows(outputs, half):
    # Include the earliest differing G1 KV position (8195) and both sides of the split.
    rows = {0, min(3, half - 1), half - 1, half, 2 * half - 1}
    native = outputs["native"].view(torch.int16).numpy()
    for name, tensor in outputs.items():
        if name == "native":
            continue
        different = (tensor.view(torch.int16).numpy() != native).any(axis=(1, 2))
        for start in (0, half):
            indices = np.flatnonzero(different[start : start + half])
            if indices.size:
                rows.add(start + int(indices[0]))
    return sorted(rows)


def _attention(q, kv, scale, positions):
    # Convert one KV head at a time. einsum uses direct reductions here, avoiding
    # a threaded BLAS dispatch per small group and a full append attention matrix.
    result = np.empty_like(q)
    group = q.shape[1] // kv.shape[2]
    future = np.arange(kv.shape[1]) > np.asarray(positions)[:, None]
    for head in range(kv.shape[2]):
        heads = slice(head * group, (head + 1) * group)
        k, v = kv[:, :, head].double().numpy()
        scores = np.einsum("rhd,td->rht", q[:, heads], k) * scale
        # Absolute row p may read keys 0 through p inclusive, independent of the FIA mask.
        np.copyto(scores, -np.inf, where=future[:, None, :])
        scores -= scores.max(axis=-1, keepdims=True)
        np.exp(scores, out=scores)
        scores /= scores.sum(axis=-1, keepdims=True)
        result[:, heads] = np.einsum("rht,td->rhd", scores, v)
    return result


def _error(actual, expected):
    delta = actual - expected
    norm = float(np.linalg.norm(expected))
    error = float(np.linalg.norm(delta))
    if not (math.isfinite(norm) and math.isfinite(error)):
        raise ValueError("Non-finite sampled attention or reference")
    return dict(max_abs=float(np.abs(delta).max()), relative_l2=error / norm if norm else (None if error else 0.0))


@torch.no_grad()
def reference(query, kv, outputs, scale, layout=G1):
    """Compare unrounded FP64 GQA rows with native and replay BF16 outputs."""
    if (
        query.ndim != 3
        or query.shape[0] != 2 * layout.half
        or query.shape[2] != layout.dim
        or not query.shape[1]
        or query.shape[1] % layout.kv_heads
        or kv.shape != layout.shape(layout.end)
        or set(outputs) != {"native", "A", "A2", "B", "C1", "C2"}
        or any(t.shape != query.shape for t in outputs.values())
        or any(t.device.type != "cpu" or t.dtype != torch.bfloat16 for t in (query, kv, *outputs.values()))
        or not math.isfinite(scale)
        or scale <= 0
    ):
        raise ValueError("Expected CPU BF16 GQA inputs and six matching layer-0 outputs")
    rows = _rows(outputs, layout.half)
    positions = [layout.prefix + row for row in rows]
    indices = torch.tensor(rows, dtype=torch.long, device="cpu")
    q = query.index_select(0, indices).double().numpy()
    expected = _attention(q, kv, float(scale), positions)
    samples = {name: t.index_select(0, indices).double().numpy() for name, t in outputs.items()}
    return [
        dict(
            abs_position=position,
            visible_tokens=position + 1,
            errors={name: _error(t[i], expected[i]) for name, t in samples.items()},
        )
        for i, position in enumerate(positions)
    ]
