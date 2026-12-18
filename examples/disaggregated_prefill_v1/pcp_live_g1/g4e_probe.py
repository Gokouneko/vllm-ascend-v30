# SPDX-License-Identifier: Apache-2.0
"""Run the L control unchanged while screening, then execute the frozen projections in E."""

from __future__ import annotations

from contextlib import contextmanager, nullcontext

from g1_verify import require
from g4b_probe import RowProbe
from g4e_mlp import MLPProbe
from g4e_plan import geometry, selected


class SplitProbe(RowProbe):
    def __init__(self, model, cfg, n, side, entry, root, *, decode=None):
        suffix, arm = 2 * cfg.half, entry["append_arm"]
        index, source = entry["trial_index"], entry["scan_index"]
        require(
            entry.get("g4e") is True
            and entry["accuracy_only"] is True
            and entry["phase"] == "trace"
            and entry["row_plan"] == geometry("D", n, suffix, arm)
            and (index > source or (index == source and arm == "L")),
            "Inconsistent G4E execution",
        )
        super().__init__(model, cfg, n, side, entry, geometry(side, n, suffix, arm), decode=decode, frozen=True)
        self.choice = self.inner = None
        if arm == "E":
            trial = dict(index=index, scan_index=source, append_arm=arm, suffix=suffix, background=n)
            self.choice = selected(root, trial, side, entry["prefix_sha256"], cfg.layers)
        if arm == "E" or index == source:
            self.inner = MLPProbe(self.layers, side, n, suffix, selected=self.choice)

    @contextmanager
    def installed(self):
        with super().installed(), self.inner.installed() if self.inner is not None else nullcontext():
            yield

    def finish(self):
        receipt = super().finish()
        if self.inner is not None:
            data = self.inner.finish()
            if self.choice is not None:
                data["selected"] = self.choice
            receipt["mlp_probe"] = data
        return receipt
