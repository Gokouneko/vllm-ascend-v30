# SPDX-License-Identifier: Apache-2.0
"""Replay and execute independent gate/up and down row layouts on dense TP=1 MLPs."""

from __future__ import annotations

from contextlib import ExitStack, contextmanager

import torch
from g1_split import temporary_method
from g1_verify import require
from g2_bootstrap import engine
from g4b_search import _bits
from g4e_plan import OPS, candidates

padded_projection = engine("projection").padded_projection


def _value(result, x):
    if isinstance(result, tuple):
        require(len(result) == 2 and result[1] is None, "Unexpected MLP deferred bias")
        result = result[0]
    require(
        isinstance(result, torch.Tensor)
        and result.ndim == 2
        and len(result) == len(x)
        and result.shape[1] > 0
        and result.dtype == x.dtype
        and result.device == x.device,
        "Invalid MLP projection output",
    )
    return result


def _blocks(forward, x, layout):
    """Call a bound forward directly so hooks see exactly one logical projection."""
    start = 0
    for rows, height, offset in layout:
        part = x[start : start + rows]
        result = padded_projection(forward, part, height, offset)
        yield _value(result, part), isinstance(result, tuple)
        del result
        start += rows


def _execute(forward, x, layout, counts):
    def run(block):
        counts.append(len(block))
        return forward(block)

    pieces, paired = [], None
    for y, wrapped in _blocks(run, x, layout):
        require(
            not pieces or (wrapped == paired and y.shape[1] == pieces[0].shape[1]),
            "Inconsistent MLP segment outputs",
        )
        pieces.append(y)
        paired = wrapped
    local = pieces[0] if len(pieces) == 1 else torch.cat(pieces)
    return (local, None) if paired else local


class MLPProbe:
    def __init__(self, layers, side, n, suffix, *, selected=None):
        require(side in ("D", "H") and n > 0 and suffix > 0 and suffix % 2 == 0 and len(layers), "Bad MLP layout")
        self.layers = layers
        self.rows = suffix // 2 + (n if side == "D" else 0)
        self.grid = candidates(side, n, suffix)
        require(self.grid and len(self.grid[-1]) == 1, "Missing L control")
        for layout in self.grid:
            require(
                len(layout) in (1, 2)
                and sum(block[0] for block in layout) == self.rows
                and all(0 < active <= height and 0 <= offset <= height - active for active, height, offset in layout),
                "Invalid MLP segment layout",
            )
        require(
            selected is None or (set(selected) == set(OPS) and all(selected[op] in self.grid for op in OPS)),
            "Unverified MLP selection",
        )
        self.selected = selected
        self.counts = {op: [] for op in OPS}
        self.first_bad = {op: [None] * len(self.grid) for op in OPS}

    @torch.no_grad()
    def _scan(self, op, index, forward, x, result):
        # H may occupy the end of the enclosing padded MLP. Replay on a private local
        # buffer so unpadded candidates see the same starting offset as in E.
        rows, _, offset = self.grid[-1][0]
        active = slice(offset, offset + rows)
        live = _value(result, x)[active]
        local = x[active].detach().clone(memory_format=torch.contiguous_format)
        before, reference = _bits(local), _bits(live)
        failures = self.first_bad[op]
        for j, layout in enumerate(self.grid):
            if failures[j] is not None and j != len(self.grid) - 1:
                continue
            start = 0
            for y, wrapped in _blocks(forward, local, layout):
                require(
                    wrapped == isinstance(result, tuple) and y.shape[1] == live.shape[1],
                    "MLP projection signature changed during replay",
                )
                # Compare one segment at a time. Never hold a full set of wide gate outputs.
                if not torch.equal(_bits(y), reference[start : start + len(y)]) and failures[j] is None:
                    failures[j] = index
                start += len(y)
                del y
        require(torch.equal(_bits(local), before), "MLP replay modified its input")
        require(torch.equal(_bits(x[active]), before), "MLP replay modified the live input")
        require(torch.equal(_bits(live), reference), "MLP replay modified the live output")

    def _wrap(self, op, index, original):
        def forward(x):
            scan = self.selected is None
            layout = self.grid[-1] if scan else self.selected[op]
            require(
                len(self.counts[op]) == index
                and x.ndim == 2
                and len(x) == (layout[0][1] if scan else self.rows)
                and x.dtype == torch.bfloat16,
                "Unexpected MLP layer or input",
            )
            counts = []
            if scan:
                counts.append(len(x))
                result = original(x)
                self._scan(op, index, original, x, result)
            else:
                result = _execute(original, x, layout, counts)
            require(counts == [height for _, height, _ in layout], "Wrong physical MLP heights")
            self.counts[op].append(counts)
            return result

        return forward

    @contextmanager
    def installed(self):
        with ExitStack() as stack:
            for i, layer in enumerate(self.layers):
                for op in OPS:
                    module = getattr(layer.mlp, op + "_proj")
                    stack.enter_context(temporary_method(module, "forward", self._wrap(op, i, module.forward)))
            yield

    def finish(self):
        require(all(len(rows) == len(self.layers) for rows in self.counts.values()), "Incomplete MLP projections")
        result = dict(counts=self.counts)
        if self.selected is None:
            result["first_bad"] = self.first_bad
        return result
