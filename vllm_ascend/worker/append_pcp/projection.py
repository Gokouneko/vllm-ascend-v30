# SPDX-License-Identifier: Apache-2.0
"""Preserve the native o_proj row count on a shorter, decoder-local append batch."""

from __future__ import annotations

import torch


def local_output_projection(forward, x: torch.Tensor, rows: int):
    """Pad the input to a dense TP=1 output projection only. Keep the optional empty bias."""
    if x.ndim != 2 or rows < len(x):
        raise ValueError("Invalid projection height")
    if rows == len(x):
        return forward(x)
    padded = x.new_zeros((rows, x.shape[1]))
    padded[: len(x)].copy_(x)
    result = forward(padded)
    if isinstance(result, tuple):
        if len(result) != 2 or result[1] is not None:
            raise ValueError("Unsupported deferred projection bias")
        y = result[0]
    else:
        y = result
    if y.shape != padded.shape or y.dtype != x.dtype or y.device != x.device:
        raise ValueError("Unexpected padded output projection")
    local = y[: len(x)]
    return (local, None) if isinstance(result, tuple) else local
