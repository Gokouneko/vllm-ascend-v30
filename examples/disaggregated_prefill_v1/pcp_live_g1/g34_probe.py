# SPDX-License-Identifier: Apache-2.0
"""The same D MLP execution for both phases, with mixed and later decode evidence only in trace."""

from __future__ import annotations

from contextlib import ExitStack, contextmanager

import torch
from g1_split import temporary_method
from g1_verify import require
from g2_bootstrap import engine
from g3_trace import DecodeTrace, _hash_rows
from g32_plan import FOCUS
from g34_plan import ARMS, STAGES, heights

local_mlp = engine("mlp").local_mlp


@contextmanager
def _order(runner, requests):
    """Read the post-reordering input batch. Never assume scheduler order equals model order."""
    order = []

    def observe(batch):
        ids = getattr(batch, "req_ids", None)
        if ids is not None:
            active = list(ids[: len(requests)])
            if len(active) == len(requests) and set(active) == set(requests):
                order[:] = active

    with ExitStack() as stack:
        original = getattr(runner, "prepare_inputs", None)
        if callable(original):

            def prepare(*args, **kwargs):
                batch = original(*args, **kwargs)
                observe(batch)
                return batch

            stack.enter_context(temporary_method(runner, "prepare_inputs", prepare))
        yield order
        if not order:
            observe(getattr(getattr(runner, "execute_model_state", None), "input_batch", None))
        if not order:
            observe(getattr(runner, "input_batch", None))


class Tail:
    """Buffer decode rows on device until all streams drain. This observer is never used during timing."""

    def __init__(self, runner, model, request):
        self.runner, self.model, self.request = runner, model, request
        self.steps = []

    def follow(self, call, sizes):
        original = self.model.forward
        n = len(sizes)
        require(all(count == 1 for count in sizes.values()), "Expected only one-token decodes after append")
        batch = []

        def forward(input_ids, positions, *args, **kwargs):
            y = original(input_ids, positions, *args, **kwargs)
            require(
                not batch
                and input_ids.ndim == 1
                and input_ids.shape == positions.shape
                and len(input_ids) >= n
                and y.ndim == 2
                and len(y) >= n
                and y.dtype == torch.bfloat16,
                "Unexpected follow-up decode batch",
            )
            # The runner may pad the forward. Keep its physical height but never hash inactive rows.
            batch.append((len(input_ids), tuple(t[:n].detach().clone() for t in (positions, input_ids, y))))
            return y

        with _order(self.runner, sizes) as order, temporary_method(self.model, "forward", forward):
            result = call()
        require(len(batch) == 1, "Missing follow-up decode")
        self.steps.append((n, order.index(self.request) if order else None, *batch[0]))
        return result

    def finish(self):
        report = dict(
            request=self.request,
            widths=[s[0] for s in self.steps],
            slots=[s[1] for s in self.steps],
            rows=[s[2] for s in self.steps],
        )
        if self.steps and None not in report["slots"]:
            positions, ids, hidden = [torch.stack([data[k][i] for _, i, _, data in self.steps]) for k in range(3)]
            report.update(positions=positions.cpu().tolist(), ids=ids.cpu().tolist(), hidden=_hash_rows(hidden))
        self.steps.clear()
        return report


class MixedProbe(DecodeTrace):
    version = "g34"
    arms = ARMS
    stages = STAGES

    def __init__(self, step, runner, *, version="g34"):
        self.version = version
        super().__init__(step.record[f"{version}_label"], step.split, step.n, step.layout)
        self.tracing = step.record["phase"] == "trace"
        self.parts = tuple(heights(self.label, self.n, self.cfg.half))
        self.replaying = False
        self.runner = runner
        self.append = step.record["request"]
        self.peers = step.record["peers"]
        self.tail = None
        if self.tracing and self.n > FOCUS:
            item = step.armed["background_requests"][FOCUS]
            ids = (item["request_id"], item.get("response_id"))
            hits = [req for req in self.peers if any(token and token in req for token in ids)]
            require(len(hits) == 1, "Cannot identify focus decode")
            self.tail = Tail(runner, step.model, hits[0])

    def history(self, layers, batch):
        if self.tracing:
            super().history(layers, batch)

    def _before_mlp(self, index, original, x):
        pass

    def _install_layer(self, stack, i, layer):
        mlp = layer.mlp
        original = mlp.forward

        def forward(x):
            require(i == len(self.counts) and x.shape == (self.rows, self.cfg.hidden), "Unexpected local MLP input")
            counts = []
            self.counts.append(counts)
            if self.tracing and self.label == "B1":
                self._before_mlp(i, original, x)
            return local_mlp(original, x, self.parts, counts)

        stack.enter_context(temporary_method(mlp, "forward", forward))
        if not self.tracing:
            return
        hook = mlp.register_forward_pre_hook(lambda _m, args: self._capture(i, "mlp_in", args[0]))
        stack.callback(hook.remove)

        def gate(_module, _args, result):
            if not self.replaying and len(self.counts[i]) == 1:
                value = result[0] if isinstance(result, tuple) else result
                require(len(value) == self.parts[0] and "gate_up_out" not in self.trace[i], "Wrong decode gate rows")
                self.trace[i]["gate_up_out"] = value[: self.n].detach().clone()

        stack.callback(mlp.gate_up_proj.register_forward_hook(gate).remove)

    @contextmanager
    def installed(self, model):
        with _order(self.runner, [*self.peers, self.append]) as order, ExitStack() as stack:
            if self.tracing:
                stack.enter_context(super().installed(model))
            else:
                for i, layer in enumerate(model.model.layers):
                    self._install_layer(stack, i, layer)
            yield
        require(not order or order[-1] == self.append, "Runner did not put the append last")
        self.order = order[:-1]

    def finish(self, last, layers):
        require(self.counts == [list(self.parts)] * self.cfg.layers, "Incomplete mixed MLP execution")
        record = dict(mlp_rows=self.counts, order=self.order)
        if self.tracing:
            record.update(self._snapshot(last, layers))
        return record
