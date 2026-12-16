# SPDX-License-Identifier: Apache-2.0
"""G1.1 instrumentation for the selected native B1, optional B2 and split C append."""

from __future__ import annotations

from contextlib import contextmanager, nullcontext

import torch_npu
from g1_worker import Append, G1Worker, save
from g11_replay import intercept, replay
from g11_trace import LayerTrace


class ReplayAppend(Append):
    replay_attention = True

    def make_trace(self):
        return LayerTrace("D" if self.split else "full", self.layout)

    @contextmanager
    def model_step(self):
        trace = self.make_trace()
        if self.split:
            self.observer = trace

        def on_native(operator, args, kwargs, result):
            report = replay(
                operator,
                args,
                kwargs,
                result,
                self.pages,
                trace,
                run_matrix=self.replay_attention and self.record["mode"] == "B1",
                layout=self.layout,
            )
            if report is not None:
                report.update(request=self.record["request"], prompt_sha256=self.record["prompt_sha256"])
                report["capture"]["torch_npu_version"] = str(getattr(torch_npu, "__version__", "unknown"))
                save(self.folder / "replay.json", report)

        capture = nullcontext() if self.split else intercept(self.layers[0].impl, torch_npu, on_native)
        with super().model_step(), trace.projections(self.model), capture:
            yield
        self.record["layer0"] = trace.records


class G11Worker(G1Worker):
    append_cls = ReplayAppend
