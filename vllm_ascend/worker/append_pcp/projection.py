# SPDX-License-Identifier: Apache-2.0
"""Preserve the native row positions of a local append shard in dense TP=1 projections."""

from __future__ import annotations

import torch


def local_output_projection(forward, x: torch.Tensor, rows: int):
    """Pad the input to a dense TP=1 output projection only. Keep the optional empty bias."""
    return padded_projection(forward, x, rows, 0, preserve_width=True)


def padded_projection(forward, x: torch.Tensor, rows: int, offset: int, *, preserve_width: bool = False):
    """Place real rows at their native offsets, then return only their outputs. QKV can change width."""
    if x.ndim != 2 or offset < 0 or offset + len(x) > rows:
        raise ValueError("Invalid projection height or offset")
    if rows == len(x):
        return forward(x)
    active = slice(offset, offset + len(x))
    padded = x.new_zeros((rows, x.shape[1]))
    padded[active].copy_(x)
    result = forward(padded)
    if isinstance(result, tuple):
        if len(result) != 2 or result[1] is not None:
            raise ValueError("Unsupported deferred projection bias")
        y = result[0]
    else:
        y = result
    if (
        not isinstance(y, torch.Tensor)
        or y.ndim != 2
        or len(y) != rows
        or (preserve_width and y.shape[1] != x.shape[1])
        or y.dtype != x.dtype
        or y.device != x.device
    ):
        raise ValueError("Unexpected padded output projection")
    local = y[active]
    if offset:
        # A contiguous H slice can still retain a nonzero storage offset and the full padded allocation.
        local = local.clone(memory_format=torch.contiguous_format)
    return (local, None) if isinstance(result, tuple) else local
