# SPDX-License-Identifier: Apache-2.0
"""Screen dense row layouts on the exact per-layer inputs of one full-height append shard."""

from __future__ import annotations

import torch
from g1_verify import require
from g2_bootstrap import engine
from g4b_plan import OPS, candidates

padded_projection = engine("projection").padded_projection


def _output(result, x, name):
    if isinstance(result, tuple):
        require(len(result) == 2 and result[1] is None, "Unexpected deferred bias during projection search")
        result = result[0]
    require(
        isinstance(result, torch.Tensor)
        and result.ndim == 2
        and len(result) == len(x)
        and (name == "qkv" or result.shape == x.shape)
        and result.dtype == x.dtype
        and result.device == x.device,
        f"Invalid {name} output during projection search",
    )
    return result


def _bits(t):
    # Reinterpret BF16 only on the host. A copy also keeps CPU snapshots independent of live storage.
    return t.detach().to("cpu", copy=True).contiguous().view(torch.int16)


class Search:
    def __init__(self, side, n, suffix, layers):
        require(side in ("D", "H") and n > 0 and suffix > 0 and suffix % 2 == 0 and layers > 0, "Invalid search layout")
        self.layers = layers
        self.rows = n + suffix // 2 if side == "D" else suffix // 2
        self.choices = candidates(side, n, suffix)
        full = (n + suffix, 0 if side == "D" else n + suffix // 2)
        require(self.choices and self.choices[-1] == full, "Missing full-height projection control")
        self.counts = dict.fromkeys(OPS, 0)
        self.first_bad = {name: [None] * len(self.choices) for name in self.counts}

    def observe(self, name, i, forward, x, result):
        require(name in self.counts and self.counts[name] == i < self.layers, "Unexpected projection search layer")
        require(x.ndim == 2 and len(x) == self.rows and x.dtype == torch.bfloat16, "Invalid projection search input")
        live = _output(result, x, name)
        before, reference = _bits(x), _bits(live)
        failures = self.first_bad[name]
        for j, (height, offset) in enumerate(self.choices):
            # The final choice repeats the real F shape at every layer, including after any instability.
            if failures[j] is not None and j != len(self.choices) - 1:
                continue
            trial = padded_projection(forward, x, height, offset, preserve_width=name != "qkv")
            y = _output(trial, x, name)
            require(y.shape == live.shape, "Projection width changed during search")
            if not torch.equal(_bits(y), reference) and failures[j] is None:
                failures[j] = i
            del y, trial
        require(torch.equal(_bits(x), before), "Projection replay modified the live input")
        require(torch.equal(_bits(live), reference), "Projection replay modified the live output")
        self.counts[name] += 1

    def finish(self):
        require(all(count == self.layers for count in self.counts.values()), "Incomplete projection search")
        return self.first_bad
