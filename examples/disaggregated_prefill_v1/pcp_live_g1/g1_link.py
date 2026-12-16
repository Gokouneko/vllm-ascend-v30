# SPDX-License-Identifier: Apache-2.0
"""Synchronous D/H link for one complete Qwen3-1.7B append, with an ordered wire format."""

from __future__ import annotations

import time
from contextlib import contextmanager

# The dtype, shape and owner of each broadcast must agree before entering HCCL.
# D supplies IDs, then each layer exchanges the first 10240 and final 2048 K/V.
# Only the final normalized hidden row crosses the link after layer 28.
_WIRE = (
    [(0, (2048,), "int64")]
    + [(0, (2, 10240, 8, 128), "bfloat16"), (1, (2, 2048, 8, 128), "bfloat16")] * 28
    + [(1, (1, 2048), "bfloat16")]
)


class Transfer:
    def __init__(self, comm, wire=None):
        self.comm = comm
        self.wire = _WIRE if wire is None else wire
        self.calls = self.tx_bytes = self.rx_bytes = 0
        self.exchange_ms = 0.0

    def __call__(self, src, shape, payload=None):
        import torch

        i = self.calls
        if i >= len(self.wire) or (src, tuple(shape)) != self.wire[i][:2]:
            raise ValueError(f"Out-of-order PCP broadcast {i}, got source {src} and shape {shape}")
        dtype = getattr(torch, self.wire[i][2])
        sending = src == self.comm.rank
        if sending:
            if (
                payload is None
                or payload.shape != tuple(shape)
                or payload.dtype != dtype
                or payload.device != self.comm.device
            ):
                raise ValueError(f"G1 broadcast {i} requires {shape} {dtype} on {self.comm.device}")
            tensor = payload.contiguous()
        else:
            if payload is not None:
                raise ValueError(f"Unexpected G1 receive payload at broadcast {i}")
            tensor = torch.empty(shape, dtype=dtype, device=self.comm.device)
        stream = torch.npu.current_stream()
        # G1 favors correctness. Wait for local compute before timing the collective,
        # then keep the contiguous temporary alive until all device reads finish.
        stream.synchronize()
        start = time.monotonic()
        self.comm.broadcast(tensor, src=src, stream=stream)
        stream.synchronize()
        self.exchange_ms += (time.monotonic() - start) * 1000
        size = tensor.numel() * tensor.element_size()
        if sending:
            self.tx_bytes += size
        else:
            self.rx_bytes += size
        self.calls += 1
        return tensor


@contextmanager
def link(rank, port, wire=None):
    import torch
    from vllm.distributed.utils import StatelessProcessGroup

    from vllm_ascend.distributed.device_communicators.pyhccl import PyHcclCommunicator

    if rank not in (0, 1) or not 1024 <= port <= 65535:
        raise ValueError("Invalid G1 rank or port")
    device = torch.device("npu", torch.npu.current_device())
    group = StatelessProcessGroup.create(host="127.0.0.1", port=port, rank=rank, world_size=2)
    comm = PyHcclCommunicator(group, device=device)
    try:
        if not comm.available or comm.disabled or (comm.rank, comm.world_size) != (rank, 2):
            raise RuntimeError("Expected an active two-rank HCCL link")
        transfer = Transfer(comm, wire)
        yield transfer
        if transfer.calls != len(transfer.wire):
            protocol = "G1" if wire is None else "G2"
            raise RuntimeError(f"Incomplete {protocol} exchange ({transfer.calls}/{len(transfer.wire)} broadcasts)")
    finally:
        comm.close()
