# SPDX-License-Identifier: Apache-2.0
"""Observe the first F split without changing its results, then apply frozen per-rank heights."""

from __future__ import annotations

from contextlib import ExitStack, contextmanager

from g1_verify import require
from g4a_probe import AppendProbe
from g4b_plan import OPS, candidates
from g4b_search import Search


class RowProbe(AppendProbe):
    def __init__(self, model, cfg, n, side, entry, rows, *, decode=None, frozen=False):
        # F and L wrap the same modules. D o_proj and MLP are owned by the decode observer.
        capture = not frozen or entry["phase"] == "trace"
        variants = ("L",)
        if entry.get("g4f"):
            variants = ("L", "H0", "U", "E")
        elif entry.get("g4e"):
            variants = ("L", "E")
        elif entry.get("g4d"):
            variants = ("L", "H0", "U")
        if frozen:
            require(
                entry["append_arm"] in variants
                and "search_index" not in entry
                and entry["phase"] in ("trace", "warmup", "timing")
                and entry.get("accuracy_only") is capture,
                "Expected a frozen G4C split",
            )
        super().__init__(model, cfg, n, side, "F", capture=capture)
        self.arm = entry["append_arm"]
        self.decode = decode
        scan = not frozen and entry["trial_index"] == entry["search_index"]
        grid = candidates(side, n, 2 * cfg.half)
        require(
            self.arm in (variants if frozen else ("F", "L"))
            and (not scan or self.arm == "F")
            and (decode is not None) == (side == "D")
            and set(rows) == set(OPS)
            and all(tuple(pair) in (grid[-1:] if self.arm == "F" else grid) for pair in rows.values()),
            "Wrong G4B projection geometry",
        )
        if decode is not None:
            require(decode.label == "OM" and decode.accuracy_only is capture, "Unexpected row probe decode path")
            decode.parts = (rows["mlp"][0],)
            decode.o_height = rows["o"][0]
        for name, receipt in self.padded.items():
            receipt[:2] = rows[name]
        self.search = Search(side, n, 2 * cfg.half, cfg.layers) if scan else None
        # Bind before either set of live wrappers is installed. Extra calls must not trigger a
        # second QKV hook, add a live layer count, or enter attention / the HCCL collectives.
        self.raw = []
        if scan:
            for i, layer in enumerate(self.layers):
                modules = (layer.self_attn.qkv_proj, layer.self_attn.o_proj, layer.mlp)
                self.raw.extend((i, name, mod, mod.forward) for name, mod in zip(OPS, modules))

    def _replay(self, i, name, original):
        def after(_module, args, result):
            if self.decode is not None:
                self.decode.replaying = True
            try:
                self.search.observe(name, i, original, args[0], result)
            finally:
                if self.decode is not None:
                    self.decode.replaying = False

        return after

    @contextmanager
    def installed(self):
        with super().installed(), ExitStack() as stack:
            for i, name, module, original in self.raw:
                handle = module.register_forward_hook(self._replay(i, name, original))
                stack.callback(handle.remove)
            yield

    def finish(self):
        receipt = super().finish()
        if self.search is not None:
            receipt["search"] = self.search.finish()
        return receipt
