# SPDX-License-Identifier: Apache-2.0
"""G5.3 owner-only capture of mixed logits, the reused append cache and first reuse logits."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import replace

import torch
from g1_split import cache_pair, check_pages, gather, temporary_method
from g1_verify import require
from g4d_capture import persist
from g5_plan import save


def capture_mixed(step, logits):
    """Keep the actual sampler order, including the final append row."""
    require(
        "g53_mixed_logits" not in step.record and logits.shape == (step.n + 1, step.record["vocab_size"]),
        "Unexpected or duplicate G5.3 mixed logits",
    )
    store = step.folder.parent / "g53-values"
    step.record["g53_mixed_logits"] = [persist(store, row, logits=True) for row in logits.detach().cpu()]


class ReuseProbe:
    """Observe one reuse forward and its corresponding inline or deferred sampler."""

    def __init__(self, step, request_id: str):
        self.step = step
        self.store = step.folder.parent / "g53-values"
        self.record = dict(request=request_id, append_request=step.record["request"], k=[], v=[])
        self.done = False
        self.last = None

    def _snapshot(self):
        from vllm.forward_context import get_forward_context

        step = self.step
        cfg = step.layout
        require(len(step.layers) == cfg.layers, "Incomplete G5.3 cache layer list")
        # The third turn consumes exactly one new block after the full mixed append.
        reuse = replace(cfg, prefix=cfg.end, half=cfg.block // 2)
        pages, _ = check_pages(get_forward_context().attn_metadata, step.layers, reuse)
        old = pages[: cfg.end // cfg.block]
        require(torch.equal(old, step.pages), "G5.3 reuse referenced different history pages")
        self.record["pages_match"] = True
        suffix = old[cfg.prefix // cfg.block :]
        for layer in step.layers:
            values = gather(cache_pair(layer, cfg), suffix)
            require(values.shape == cfg.shape(cfg.end - cfg.prefix), "Wrong G5.3 append KV shape")
            for name, tensor in zip(("k", "v"), values):
                self.record[name].append(persist(self.store, tensor))

    @contextmanager
    def installed(self):
        require(not self.done, "G5.3 reuse already sampled")
        model = self.step.model
        forward, logits = model.forward, model.compute_logits

        def observe_forward(*args, **kwargs):
            require(self.last is None, "Duplicate G5.3 reuse forward")
            self._snapshot()
            hidden = forward(*args, **kwargs)
            self.last = hidden[-1:].detach().clone()
            return hidden

        def observe_logits(hidden_states, *args, **kwargs):
            require(
                self.last is not None and "logits" not in self.record and torch.equal(hidden_states, self.last),
                "Expected the final G5.3 reuse hidden row exactly once",
            )
            result = logits(hidden_states, *args, **kwargs)
            require(result.shape == (1, self.step.record["vocab_size"]), "Wrong G5.3 reuse logits shape")
            self.record["logits"] = persist(self.store, result[0], logits=True)
            return result

        with (
            temporary_method(model, "forward", observe_forward),
            temporary_method(model, "compute_logits", observe_logits),
        ):
            yield
        require(self.last is not None, "Missing G5.3 reuse forward")
        if "logits" in self.record:
            save(self.step.folder / "g53-reuse.json", self.record)
            self.done = True
