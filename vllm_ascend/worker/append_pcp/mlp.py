# SPDX-License-Identifier: Apache-2.0
"""Run a dense, token-wise MLP on a decode-first local append batch."""

from __future__ import annotations

import torch


def local_mlp(forward, x: torch.Tensor, parts: tuple[int, ...], counts: list[int]) -> torch.Tensor:
    """Keep the local token order and discard any diagnostic padding before residual addition."""
    if x.ndim != 2 or len(parts) not in (1, 2) or min(parts) < 1 or counts:
        raise ValueError("Invalid dense MLP partition")

    def run(block):
        counts.append(len(block))
        y = forward(block)
        if not isinstance(y, torch.Tensor) or y.shape != block.shape or y.dtype != x.dtype or y.device != x.device:
            raise ValueError("Unexpected local MLP result")
        return y

    if len(parts) == 2:
        if sum(parts) != len(x):
            raise ValueError("MLP partition does not cover the local rows")
        first = parts[0]
        return torch.cat((run(x[:first]), run(x[first:])))
    if parts[0] < len(x):
        raise ValueError("MLP padding cannot drop local tokens")
    if parts[0] == len(x):
        return run(x)
    padded = x.new_zeros((parts[0], x.shape[1]))
    padded[: len(x)].copy_(x)
    return run(padded)[: len(x)]
