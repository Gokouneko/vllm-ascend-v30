# SPDX-License-Identifier: Apache-2.0
"""Observe append shards at the first two Qwen3 layers and align selected dense projections."""

from __future__ import annotations

from contextlib import ExitStack, contextmanager

import torch
from g1_split import temporary_method
from g1_verify import require
from g2_bootstrap import engine
from g4a_compare import STAGES
from g11_trace import fingerprint

padded_projection = engine("projection").padded_projection


class AppendProbe:
    def __init__(self, model, cfg, n, side, arm, *, capture=True):
        self.layers = model.model.layers
        self.capture = capture
        require(len(self.layers) == cfg.layers >= 2 and cfg.half > 0 and n > 0, "Invalid append probe layout")
        require(
            (side == "B1" and arm == "B1") or (side in ("D", "H") and arm in ("R", "Q", "F")),
            "Invalid append probe arm",
        )
        self.side, self.arm = side, arm
        self.full = n + 2 * cfg.half
        self.rows = {"B1": self.full, "D": n + cfg.half, "H": cfg.half}[side]
        self.offset = n + cfg.half if side == "H" else 0
        self.hidden = cfg.hidden
        self.spans = {}
        if side != "H":
            self.spans["D"] = slice(n, n + cfg.half)
        if side != "D":
            self.spans["H"] = slice(-cfg.half, None)
        self.samples = {key: {} for key in self.spans}
        # On D, RecheckProbe owns o_proj and MLP, including their F-arm padding.
        names = ["qkv"] if arm in ("Q", "F") else []
        if side == "H" and arm == "F":
            names.extend(("o", "mlp"))
        self.padded = {name: [self.full, self.offset, self.rows, 0] for name in names}

    def _wrap(self, stack, module, name, layer):
        original = module.forward
        record = self.padded[name]

        def forward(x):
            require(
                record[3] == layer and x.shape == (self.rows, self.hidden),
                f"Wrong layer order or local input shape for {name}",
            )
            result = padded_projection(original, x, record[0], record[1], preserve_width=name != "qkv")
            record[3] += 1
            return result

        stack.enter_context(temporary_method(module, "forward", forward))

    def _capture(self, key, value):
        if isinstance(value, tuple):
            require(len(value) == 2 and value[1] is None, "Unexpected projection bias")
            value = value[0]
        require(
            value.ndim == 2 and len(value) == self.rows and value.dtype == torch.bfloat16,
            f"Invalid local rows for {key}",
        )
        for side, span in self.spans.items():
            require(key not in self.samples[side], f"Repeated append observation for {key}")
            self.samples[side][key] = value[span].detach().clone()

    def _watch(self, stack, module, prefix):
        # Hooks see local inputs and cropped outputs, even when the bound forward runs padded rows.
        pre = module.register_forward_pre_hook(lambda _m, args: self._capture(prefix + "_in", args[0]))
        stack.callback(pre.remove)
        post = module.register_forward_hook(lambda _m, _args, y: self._capture(prefix + "_out", y))
        stack.callback(post.remove)

    @contextmanager
    def installed(self):
        with ExitStack() as stack:
            for i, layer in enumerate(self.layers):
                modules = dict(qkv=layer.self_attn.qkv_proj, o=layer.self_attn.o_proj, mlp=layer.mlp)
                for name in self.padded:
                    self._wrap(stack, modules[name], name, i)
                if not self.capture:
                    continue
                if i == 0:
                    for name, module in modules.items():
                        self._watch(stack, module, name)
                elif i == 1:
                    self._watch(stack, modules["qkv"], "next_qkv")
            yield

    def finish(self):
        # Only hash device snapshots once the D/H exchange has finished.
        require(all(row[3] == len(self.layers) for row in self.padded.values()), "Missing padded projections")
        if not self.capture:
            return dict(side=self.side, arm=self.arm, padded=self.padded)
        stages = {}
        for side, data in self.samples.items():
            require(set(data) == set(STAGES), "Incomplete append observations")
            stages[side] = {key: fingerprint(data.pop(key)) for key in STAGES}
        return dict(side=self.side, arm=self.arm, padded=self.padded, stages=stages)
