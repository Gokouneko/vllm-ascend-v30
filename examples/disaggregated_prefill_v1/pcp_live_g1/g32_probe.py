# SPDX-License-Identifier: Apache-2.0
"""One D mixed step only. Observe live decode rows and isolate the o_proj GEMM height."""

from __future__ import annotations

import torch
from g1_split import temporary_method
from g1_verify import require
from g3_trace import DecodeTrace, _hash_rows
from g12_projection import _tensor
from g32_plan import ARMS, STAGES


class DecodeProbe(DecodeTrace):
    version = "g32"
    arms = ARMS
    stages = STAGES

    def _replay(self, original, actual, y):
        """Compare two views of one allocation with identical leading bytes. Leave the served result intact."""
        saved = y.clone()
        padded = self._padded(actual)
        short = padded[: self.short]
        for name, z in (("repeat", actual), ("short", short), ("padded", padded)):
            self.replay[name] = _tensor(original(z), z)[: self.n].detach().clone()
        require(torch.equal(saved, y), "Replay overwrote the live projection result")
        require(torch.equal(short, actual[: self.short]), "Replay modified the shared projection input")

    def _projection(self, i, original):
        def run(x):
            require(i == len(self.counts) and x.shape == (self.rows, self.cfg.hidden), "Unexpected o_proj shape/order")
            self._capture(i, "o_in", x)
            actual = self._padded(x) if self.label == "O" else x
            self.counts.append(len(actual))
            result = original(actual)
            y = _tensor(result, actual)
            if i == 0:
                self._replay(original, actual, y)
            self._capture(i, "o_out", y[: self.rows])
            if self.label != "O":
                return result
            # No extra rows reach the residual, attention, KV cache or sampler.
            local = y[: self.rows]
            return (local, None) if isinstance(result, tuple) else local

        return run

    def _install_layer(self, stack, i, layer):
        proj = layer.self_attn.o_proj
        stack.enter_context(temporary_method(proj, "forward", self._projection(i, proj.forward)))

    def finish(self, last, layers):
        return dict(
            **self._snapshot(last, layers),
            o_rows=self.counts,
            replay={name: _hash_rows(x) for name, x in self.replay.items()},
        )
