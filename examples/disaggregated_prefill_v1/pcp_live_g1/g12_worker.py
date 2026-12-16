# SPDX-License-Identifier: Apache-2.0
"""Observe layer 0 in B1/B2/C, replaying only the real B1 output projection."""

from __future__ import annotations

from contextlib import contextmanager

from g1_worker import G1Worker, save
from g11_worker import ReplayAppend
from g12_projection import ProjectionTrace


class ProjectionAppend(ReplayAppend):
    replay_attention = False
    trace_projection = True

    def make_trace(self):
        self.probe = ProjectionTrace("D" if self.split else "full", self.layout, run_matrix=self.record["mode"] == "B1")
        return self.probe

    @contextmanager
    def model_step(self):
        with super().model_step():
            yield
        self.record["projection"] = self.probe.metadata
        if self.record["mode"] == "B1":
            report = self.probe.report
            report.update(request=self.record["request"], prompt_sha256=self.record["prompt_sha256"])
            save(self.folder / "projection.json", report)


class G12Worker(G1Worker):
    append_cls = ProjectionAppend
