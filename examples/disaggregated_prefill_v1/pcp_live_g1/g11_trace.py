# SPDX-License-Identifier: Apache-2.0
"""Fingerprint the same logical rows in a full forward and in actual D/H forwards."""

from __future__ import annotations

import hashlib
from contextlib import ExitStack, contextmanager

import torch
from g1_split import G1
from g11_compare import STAGES


def fingerprint(tensor):
    """Hash logical BF16 bits, independent of strides and flattened head dimensions."""
    if tensor.dtype != torch.bfloat16:
        raise ValueError("G1.1 requires BF16 activations")
    bits = tensor.detach().cpu().contiguous().view(torch.int16).numpy()
    return hashlib.sha256(bits).hexdigest()


class LayerTrace:
    def __init__(self, side, layout=G1):
        if side not in ("D", "H", "full"):
            raise ValueError("Unknown layer trace side")
        self.layout = layout
        self.records = {k: {} for k in (("D", "H") if side == "full" else (side,))}

    def _rows(self, field, tensor):
        if isinstance(tensor, tuple):
            tensor = tensor[0]
        if tensor.shape[0] != self.layout.half * len(self.records):
            raise ValueError(f"Unexpected token count for {field}")
        for row, part in zip(self.records.values(), tensor.split(self.layout.half)):
            if field in row:
                raise ValueError(f"Repeated observation of {field}")
            row[field] = fingerprint(part)

    def __call__(self, query, history, output):
        cfg = self.layout
        end = cfg.end if "H" in self.records else cfg.middle
        if history.shape != cfg.shape(end) or output.numel() != query.numel():
            raise ValueError("Invalid layer 0 KV or attention shape")
        self._rows("query", query)
        self._rows("attention", output)
        # H receives the prefix and D's local K/V, then adds its own tail.
        history = history.detach().cpu()
        for name, tensor in zip(("key", "value"), history):
            common = fingerprint(tensor[: cfg.middle])
            for row in self.records.values():
                row["history_" + name] = common
            if "H" in self.records:
                self.records["H"]["tail_" + name] = fingerprint(tensor[cfg.middle :])

    @contextmanager
    def projections(self, model):
        first, second = model.model.layers[:2]
        with ExitStack() as handles:

            def watch(module, field, before=False):
                if before:
                    hook = module.register_forward_pre_hook(lambda _mod, args: self._rows(field, args[0]))
                else:
                    hook = module.register_forward_hook(lambda _mod, _args, out: self._rows(field, out))
                handles.callback(hook.remove)

            watch(first.self_attn.o_proj, "o_input", before=True)
            watch(first.self_attn.o_proj, "o_output")
            watch(first.mlp, "mlp_input", before=True)
            watch(first.mlp, "mlp_output")
            watch(second.self_attn.qkv_proj, "next_qkv_input", before=True)
            watch(second.self_attn.qkv_proj, "next_qkv_output")
            yield
        for side, data in self.records.items():
            missing = [k for k in STAGES if k not in data and (side == "H" or not k.startswith("tail_"))]
            if missing:
                raise RuntimeError(f"Incomplete layer trace on {side}, missing {missing}")
