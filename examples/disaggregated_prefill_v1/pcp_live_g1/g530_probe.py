# SPDX-License-Identifier: Apache-2.0
"""Sample device intervals and existing KV fences during one diagnostic PCP forward."""

from __future__ import annotations

import time
from contextlib import ExitStack, contextmanager
from math import isfinite

import torch
from g1_split import temporary_method
from g1_verify import LAYERS, require
from g530_plan import DEVICE_STAGES

_PROJECTIONS = ("qkv", "o", "gate_up", "down")


class _Timer:
    def __init__(self, stack, layers):
        self._stack = stack
        self._layers = list(layers)
        self._events = {
            (i, key): (torch.npu.Event(enable_timing=True), torch.npu.Event(enable_timing=True))
            for i in sorted(layers)
            for key in DEVICE_STAGES
        }
        self._order = iter(self._events)
        self._done = self._calls = self._outer_ns = 0
        self._wrapped = self._closed = False
        self._fences = []

    def _time(self, index, key, fn, args, kwargs):
        pair = (index, key)
        if pair not in self._events:
            return fn(*args, **kwargs)
        require(next(self._order, None) == pair, "Unexpected G5.30 operation order")
        start, end = self._events[pair]
        start.record()
        value = fn(*args, **kwargs)
        end.record()
        self._done += 1
        return value

    def _projection(self, module, index, key):
        original = module.forward

        def forward(*args, **kwargs):
            return self._time(index, key, original, args, kwargs)

        self._stack.enter_context(temporary_method(module, "forward", forward))

    def _exchange(self, transfer):
        exchange = transfer.exchange_layer
        transfer._g530_fences = self._fences
        self._stack.callback(delattr, transfer, "_g530_fences")

        def measured(index, *args, **kwargs):
            require(index == self._calls, "Unexpected G5.30 exchange layer")
            before = time.monotonic_ns()
            result = exchange(index, *args, **kwargs)
            self._outer_ns += time.monotonic_ns() - before
            self._calls += 1
            return result

        self._stack.enter_context(temporary_method(transfer, "exchange_layer", measured))

    def wrap_step(self, step):
        """Attach to the actual group step, keeping cache assembly outside the attention interval."""
        require(self._stack is not None and not self._wrapped, "Expected one active G5.30 step")
        self._wrapped = True
        cache, attention = step._cache, step.attention
        pending = None

        def assemble(index, *args, **kwargs):
            nonlocal pending
            require(pending is None and index == self._calls - 1, "Unexpected G5.30 cache layer")
            pending = index
            return self._time(index, "cache", cache, (index, *args), kwargs)

        def attend(*args, **kwargs):
            nonlocal pending
            require(pending is not None, "Missing G5.30 cache layer")
            index, pending = pending, None
            return self._time(index, "attention", attention, args, kwargs)

        self._stack.enter_context(temporary_method(step, "_cache", assemble))
        self._stack.enter_context(temporary_method(step, "attention", attend))
        return step

    def receipt(self):
        """Read the sampled events only after the forward's existing completion fence."""
        require(
            self._closed and self._done == len(self._events) and self._calls == len(self._fences) == LAYERS,
            "Incomplete G5.30 profile",
        )
        outer, pre_sync = self._outer_ns / 1e6, sum(self._fences)
        require(
            all(isfinite(ms) and ms >= 0 for ms in self._fences) and pre_sync <= outer,
            "Invalid G5.30 KV fence timing",
        )
        device = {}
        for key in DEVICE_STAGES:
            values = []
            for i in self._layers:
                start, end = self._events[i, key]
                elapsed = float(start.elapsed_time(end))
                require(isfinite(elapsed) and elapsed >= 0, "Invalid G5.30 device timing")
                values.append(elapsed)
            device[key] = values
        return dict(
            layers=list(self._layers),
            device_ms=device,
            kv_outer_ms=outer,
            kv_pre_sync_ms=pre_sync,
            kv_calls=self._calls,
        )


@contextmanager
def profile(model, transfer, layers):
    blocks = model.model.layers
    require(
        len(blocks) == LAYERS
        and len(layers) in (4, 5)
        and all(type(i) is int and 0 <= i < LAYERS for i in layers)
        and len(set(layers)) == len(layers),
        "Invalid G5.30 layers",
    )
    require("_g530_fences" not in vars(transfer), "G5.30 profile already active")
    with ExitStack() as stack:
        timer = _Timer(stack, layers)
        timer._exchange(transfer)
        for i in layers:
            attn, mlp = blocks[i].self_attn, blocks[i].mlp
            modules = (attn.qkv_proj, attn.o_proj, mlp.gate_up_proj, mlp.down_proj)
            for key, module in zip(_PROJECTIONS, modules):
                timer._projection(module, i, key)
        try:
            yield timer
        finally:
            timer._stack = None
    timer._closed = True
