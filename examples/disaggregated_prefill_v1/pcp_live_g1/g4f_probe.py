# SPDX-License-Identifier: Apache-2.0
"""Apply frozen G4F timing layouts without calibration, tensor snapshots or projection replays."""

from __future__ import annotations

from contextlib import contextmanager, nullcontext

import g4f_plan
from g1_verify import require
from g4b_probe import RowProbe
from g4e_mlp import MLPProbe


def timing_fields(trial):
    label = trial["g4f_arm"]
    arm = "B1" if label == "R" else label
    require(
        trial["phase"] in ("warmup", "timing")
        and trial["accuracy_only"] is False
        and trial["append_arm"] == arm
        and trial["mode"] == ("B1" if arm == "B1" else "C")
        and trial["g4_candidate"] == "OM"
        and "scan_index" not in trial
        and "search_index" not in trial,
        "Invalid G4F timing trial",
    )
    fields = dict(g4f=True, g4f_arm=label, accuracy_only=False)
    if arm != "B1":
        fields["row_plan"] = g4f_plan.geometry("D", trial["background"], trial["suffix"], arm)
    return fields


class TimingProbe(RowProbe):
    def __init__(self, model, cfg, n, side, entry, *, decode=None):
        suffix, arm = 2 * cfg.half, entry["append_arm"]
        require(
            entry.get("g4f") is True
            and (entry["g4f_arm"] == arm or (entry.get("g4h") is True and entry["g4f_arm"] == "A" and arm == "E"))
            and entry["phase"] in ("warmup", "timing")
            and entry["accuracy_only"] is False
            and "scan_index" not in entry
            and entry["row_plan"] == g4f_plan.geometry("D", n, suffix, arm),
            "Inconsistent G4F timing entry",
        )
        rows = g4f_plan.geometry(side, n, suffix, arm)
        super().__init__(model, cfg, n, side, entry, rows, decode=decode, frozen=True)
        self.inner = None
        if arm == "E":
            # Preserve G4E's offsets, physical segment sizes and crop behavior on both ranks.
            choice = g4f_plan.selected(side, n, suffix)
            require(choice is not None, "G4F requires a fixed E selection")
            self.inner = MLPProbe(self.layers, side, n, suffix, selected=choice)

    @contextmanager
    def installed(self):
        with super().installed(), self.inner.installed() if self.inner is not None else nullcontext():
            yield

    def finish(self):
        receipt = super().finish()
        if self.inner is not None:
            receipt["mlp_probe"] = dict(self.inner.finish(), selected=self.inner.selected)
        return receipt
