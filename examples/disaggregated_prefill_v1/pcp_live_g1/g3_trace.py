# SPDX-License-Identifier: Apache-2.0
"""Shared layer hooks and live decode KV evidence for mixed-step accuracy controls."""

from __future__ import annotations

from contextlib import ExitStack, contextmanager

import torch
from g1_verify import require
from g11_trace import fingerprint


def _hash_rows(tensor):
    return [fingerprint(row) for row in tensor.detach().cpu()]


class DecodeTrace:
    """Install observers on the decoder for a single verified mixed step."""

    arms = ()
    stages = ()

    def __init__(self, label, split, peers, cfg):
        require(label in self.arms and split == (label != "B1"), "Wrong decode worker mode")
        self.cfg, self.n, self.label = cfg, peers, label
        self.short = peers + cfg.half
        self.full = peers + 2 * cfg.half
        self.rows = self.short if split else self.full
        self.trace = [{} for _ in range(cfg.layers)]
        self.counts = []
        self.prior = []
        self.replay = {}

    def history(self, layers, batch):
        """Gather only active blocks. Exclude the pending decode slot and all uninitialized block tails."""
        block = self.cfg.block
        lengths = [length - 1 for length in batch.lengths[:-1]]
        require(len(lengths) == self.n and min(lengths) > 0 and not self.prior, "Invalid decode history")
        pages = [(length + block - 1) // block for length in lengths]
        index = torch.cat([batch.table[i, :n] for i, n in enumerate(pages)]).long()
        self.slots = batch.slots[: self.n].to(dtype=torch.long, copy=True)
        for layer in layers:
            # Bound scratch space to one layer even with all sixteen backgrounds active.
            kv = torch.stack([t.index_select(0, index) for t in layer.kv_cache]).cpu()
            self.prior.append(
                [fingerprint(part.flatten(1, 2)[:, :length]) for part, length in zip(kv.split(pages, dim=1), lengths)]
            )

    def _capture(self, i, field, value):
        if isinstance(value, tuple):
            value = value[0]
        require(
            field not in self.trace[i]
            and value.ndim == 2
            and len(value) == self.rows
            and value.dtype == torch.bfloat16,
            f"Unexpected layer {i} {field} in mixed step",
        )
        self.trace[i][field] = value[: self.n].detach().clone()

    def _padded(self, x):
        result = x.new_zeros((self.full, self.cfg.hidden))
        result[: self.short].copy_(x[: self.short])
        return result

    @contextmanager
    def installed(self, model):
        with ExitStack() as stack:
            for i, layer in enumerate(model.model.layers):
                attn = layer.self_attn
                pre = attn.qkv_proj.register_forward_pre_hook(lambda _m, args, i=i: self._capture(i, "qkv_in", args[0]))
                stack.callback(pre.remove)
                for module, field in ((attn.qkv_proj, "qkv_out"), (layer.mlp, "mlp_out")):
                    hook = module.register_forward_hook(
                        lambda _m, _args, out, i=i, field=field: self._capture(i, field, out)
                    )
                    stack.callback(hook.remove)
                self._install_layer(stack, i, layer)
            yield

    def _snapshot(self, last, layers):
        require(len(self.prior) == len(self.counts) == self.cfg.layers, "Incomplete decode layer capture")
        data = []
        for i, layer in enumerate(layers):
            require(set(self.trace[i]) == set(self.stages), "Incomplete decode projection trace")
            # Read the just-written background K/V from the real slots while the worker still owns this step.
            current = torch.stack(
                [t.view(-1, self.cfg.kv_heads, self.cfg.dim).index_select(0, self.slots) for t in layer.kv_cache], dim=1
            )
            data.append(
                dict(
                    history=self.prior[i],
                    written=_hash_rows(current),
                    **{field: _hash_rows(self.trace[i][field]) for field in self.stages},
                )
            )
        return dict(layers=data, hidden=_hash_rows(last[: self.n]))
