# SPDX-License-Identifier: Apache-2.0
"""Compare synchronized per-source broadcasts with one ordered stream submission per KV layer."""

from __future__ import annotations

import time


class HotTransfer:
    """Keep the G5 wire and traffic counters. Only the KV synchronization boundary may change."""

    def __init__(self, base, cfg, width, method):
        tokens = 2 * cfg.half
        if (
            method not in ("serial", "layer")
            or type(width) is not int
            or width not in (2, 4, 8)
            or cfg.layers <= 0
            or cfg.block <= 0
            or tokens <= 0
            or tokens % (cfg.block * width)
            or type(base.comm.rank) is not int
            or not 0 <= base.comm.rank < width
        ):
            raise ValueError("Invalid G5.15 hot transfer configuration")
        self._shape = cfg.shape(tokens // width)
        self._layer_wire = [(src, self._shape, "bfloat16") for src in range(width)]
        expected = (
            [(0, (tokens,), "int64")] + self._layer_wire * cfg.layers + [(width - 1, (1, cfg.hidden), "bfloat16")]
        )
        if base.wire != expected or any((base.calls, base.tx_bytes, base.rx_bytes, base.exchange_ms)):
            raise ValueError("Expected a fresh G5.15 append wire")
        self._base = base
        self._method = method
        self._width = width
        self._layers = cfg.layers
        self._done = self._syncs = 0
        self._ids_ms = self._before_hidden_ms = None
        self._pending = None
        self._failed = False

    def __getattr__(self, name):
        return getattr(self._base, name)

    def _single(self, src, shape, payload):
        try:
            return self._base(src, shape, payload)
        except BaseException:
            import torch

            # The exception traceback still owns G1's send/receive buffer. Drain before unwinding it.
            torch.npu.current_stream().synchronize()
            raise

    def __call__(self, src, shape, payload=None):
        base = self._base
        ids = base.calls == 0
        if self._failed or not (ids or (self._done == self._layers and base.calls == len(base.wire) - 1)):
            raise ValueError("Expected an ordered G5.15 ID or hidden-state broadcast")
        before = base.exchange_ms
        self._failed = True
        result = self._single(src, shape, payload)
        if ids:
            self._ids_ms = base.exchange_ms
        else:
            self._before_hidden_ms = before
        self._failed = False
        return result

    def exchange_layer(self, index, rank, payload):
        import torch

        base = self._base
        if (
            self._failed
            or self._ids_ms is None
            or type(index) is not int
            or index != self._done
            or index >= self._layers
            or type(rank) is not int
            or rank != base.comm.rank
            or base.calls != 1 + index * self._width
            or base.wire[base.calls : base.calls + self._width] != self._layer_wire
            or not isinstance(payload, torch.Tensor)
            or payload.shape != self._shape
            or payload.dtype != torch.bfloat16
            or payload.device != base.comm.device
        ):
            raise ValueError("Invalid G5.15 layer, rank, wire or KV payload")
        self._failed = True
        if self._method == "serial":
            parts = [self._single(src, self._shape, payload if src == rank else None) for src in range(self._width)]
            self._syncs += 2 * self._width
        else:
            parts = self._submit(rank, payload)
        self._done += 1
        self._failed = False
        return parts

    def _submit(self, rank, payload):
        import torch

        base = self._base
        parts = [
            payload.contiguous()
            if src == rank
            else torch.empty(self._shape, dtype=payload.dtype, device=payload.device)
            for src in range(self._width)
        ]
        stream = torch.npu.current_stream()
        stream.synchronize()
        self._syncs += 1
        # PyHCCL uses raw pointers. Retain all buffers through the trailing fence, even on partial submission.
        self._pending = parts
        start = time.monotonic()
        try:
            for src, part in enumerate(parts):
                base.comm.broadcast(part, src=src, stream=stream)
        finally:
            stream.synchronize()
            self._pending = None
        base.exchange_ms += (time.monotonic() - start) * 1000
        self._syncs += 1
        size = payload.numel() * payload.element_size()
        base.tx_bytes += size
        base.rx_bytes += (self._width - 1) * size
        base.calls += self._width
        return parts

    def receipt(self):
        base = self._base
        if self._failed or self._done != self._layers or self._before_hidden_ms is None or base.calls != len(base.wire):
            raise RuntimeError("Incomplete G5.15 hot transfer")
        return dict(
            method=self._method,
            layers=self._done,
            kv_calls=base.calls - 2,
            kv_syncs=self._syncs,
            ids_exchange_ms=self._ids_ms,
            kv_exchange_ms=self._before_hidden_ms - self._ids_ms,
            hidden_exchange_ms=base.exchange_ms - self._before_hidden_ms,
        )
