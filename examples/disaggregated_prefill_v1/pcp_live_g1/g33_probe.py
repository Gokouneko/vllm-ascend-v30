# SPDX-License-Identifier: Apache-2.0
"""Observe the actual Qwen3 MLP in the D mixed step. H and attention keep the C layout."""

from __future__ import annotations

import torch
from g1_split import temporary_method
from g1_verify import require
from g3_trace import DecodeTrace, _hash_rows
from g33_plan import ARMS, INNER, STAGES, rows


class MLPProbe(DecodeTrace):
    version = "g33"
    arms = ARMS
    stages = STAGES

    def _install_layer(self, stack, i, layer):
        proj = layer.self_attn.o_proj
        pre = proj.register_forward_pre_hook(lambda _m, args: self._capture(i, "o_in", args[0]))
        stack.callback(pre.remove)
        post = proj.register_forward_hook(lambda _m, _args, y: self._capture(i, "o_out", y))
        stack.callback(post.remove)
        mlp = layer.mlp
        require(hasattr(mlp, "gate_up_proj") and hasattr(mlp, "down_proj"), "Expected a dense Qwen3 MLP")
        for module, field in ((mlp.gate_up_proj, "gate_up_out"), (mlp.down_proj, "down_out")):
            hook = module.register_forward_hook(lambda _m, _args, y, field=field: self._observe(i, field, y))
            stack.callback(hook.remove)
        # The down projection consumes the activation even when the activation itself is fused.
        down = mlp.down_proj.register_forward_pre_hook(lambda _m, args: self._observe(i, "down_in", args[0]))
        stack.callback(down.remove)
        stack.enter_context(temporary_method(mlp, "forward", self._forward(i, mlp.forward)))

    def _observe(self, i, field, value):
        index, height, data = self.active
        if isinstance(value, tuple):
            require(len(value) == 2 and value[1] is None, "Unexpected MLP bias output")
            value = value[0]
        require(
            i == index
            and field not in data
            and value.ndim == 2
            and value.dtype == torch.bfloat16
            and len(value) == height,
            f"Unexpected MLP intermediate at layer {i} {field}",
        )
        data[field] = value[: self.n].detach().clone()

    def _call(self, i, original, x):
        data = {}
        self.active = i, len(x), data
        try:
            y = original(x)
        finally:
            self.active = None
        require(
            torch.is_tensor(y)
            and y.shape == x.shape
            and y.dtype == x.dtype
            and y.device == x.device
            and tuple(data) == INNER,
            f"Expected gate_up, activation and down projection at layer {i}",
        )
        return y, data

    def _replay(self, original, live_input, live_result, x):
        # Replay the bound MLP, never the attention or the surrounding residual. Use views of the
        # same allocation for the four alternative heights, with identical leading decode rows.
        saved = live_result.clone()
        padded = self._padded(x)
        self.replay_rows = {}
        head = rows("S", self.n, self.cfg.half)[0]
        for name, z in (
            ("repeat", live_input),
            ("short", padded[: self.short]),
            ("padded", padded),
            ("head", padded[:head]),
            ("decode", padded[: self.n]),
        ):
            y, data = self._call(0, original, z)
            self.replay_rows[name] = len(z)
            self.replay[name] = dict(**data, mlp_out=y[: self.n].detach().clone())
        require(torch.equal(saved, live_result), "MLP replay overwrote the live result")
        require(torch.equal(padded[: self.short], x[: self.short]), "MLP replay modified the shared input")

    def _forward(self, i, original):
        def run(x):
            require(i == len(self.counts) and x.shape == (self.rows, self.cfg.hidden), "Unexpected MLP order or shape")
            self._capture(i, "mlp_in", x)
            parts = rows(self.label, self.n, self.cfg.half)
            actual = self._padded(x) if self.label == "M" else x
            chunks = actual.split(parts)
            first, data = self._call(i, original, chunks[0])
            self.trace[i].update(data)
            if i == 0:
                self._replay(original, chunks[0], first, x)
            # Only the first chunk contains decodes. Both chunks use the very same D weights.
            if len(chunks) == 2:
                tail, _ = self._call(i, original, chunks[1])
                result = torch.cat((first, tail))
            else:
                result = first[: self.rows] if self.label == "M" else first
            self.counts.append([len(chunk) for chunk in chunks])
            return result

        return run

    def finish(self, last, layers):
        return dict(
            **self._snapshot(last, layers),
            mlp_rows=self.counts,
            replay_rows=self.replay_rows,
            replay={name: {field: _hash_rows(v) for field, v in trace.items()} for name, trace in self.replay.items()},
        )
