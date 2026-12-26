# SPDX-License-Identifier: Apache-2.0
"""Exchange complete KV shards with ordered broadcasts or one AllGather per layer."""

from __future__ import annotations

import time


class HotTransfer:
    """Keep G5's logical wire positions and byte counters independent of the physical collective."""

    def __init__(self, base, cfg, width, method, *, audit=False):
        tokens = 2 * cfg.half
        if (
            method not in ("serial", "layer", "gather")
            or type(audit) is not bool
            or (audit and method != "gather")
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
        self._gather = None
        if method == "gather":
            from g517_link import AllGather

            self._gather = AllGather(base.comm, width, audit)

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
        if self._gather is None:
            buffers = [
                payload.contiguous()
                if src == rank
                else torch.empty(self._shape, dtype=payload.dtype, device=payload.device)
                for src in range(self._width)
            ]
        else:
            buffers = (payload.contiguous(), payload.new_empty((self._width, *self._shape)))
        stream = torch.npu.current_stream()
        fences = vars(self).get("_g530_fences")
        if fences is not None:
            before = time.monotonic_ns()
        stream.synchronize()
        if fences is not None:
            fences.append((time.monotonic_ns() - before) / 1e6)
        self._syncs += 1
        # PyHCCL uses raw pointers. Retain all buffers through the trailing fence, even on partial submission.
        self._pending = buffers
        start = time.monotonic()
        try:
            if self._gather is None:
                for src, part in enumerate(buffers):
                    base.comm.broadcast(part, src=src, stream=stream)
            else:
                self._gather.submit(*buffers, stream)
        finally:
            stream.synchronize()
            self._pending = None
        base.exchange_ms += (time.monotonic() - start) * 1000
        self._syncs += 1
        parts = buffers if self._gather is None else self._gather.unpack(*buffers)
        size = payload.numel() * payload.element_size()
        base.tx_bytes += size
        base.rx_bytes += (self._width - 1) * size
        base.calls += self._width
        return parts

    def receipt(self):
        base = self._base
        if self._failed or self._done != self._layers or self._before_hidden_ms is None or base.calls != len(base.wire):
            raise RuntimeError("Incomplete G5.15 hot transfer")
        result = dict(
            method=self._method,
            layers=self._done,
            kv_calls=self._gather.calls if self._gather is not None else base.calls - 2,
            kv_syncs=self._syncs,
            ids_exchange_ms=self._ids_ms,
            kv_exchange_ms=self._before_hidden_ms - self._ids_ms,
            hidden_exchange_ms=base.exchange_ms - self._before_hidden_ms,
        )
        if self._gather is not None and self._gather.digest is not None:
            result["gathered_sha256"] = self._gather.digest.hexdigest()
        return result
