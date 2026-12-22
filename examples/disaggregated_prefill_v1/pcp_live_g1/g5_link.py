# SPDX-License-Identifier: Apache-2.0
"""A trial-local HCCL group with fixed physical ranks and owner-relative shard ranks."""

from __future__ import annotations

import hashlib
from contextlib import contextmanager

from g1_link import Transfer


class _LogicalComm:
    """Translate only the root of each broadcast. Never rotate the actual communicator."""

    def __init__(self, comm, route, device):
        self.comm = comm
        self.device = comm.device
        self.rank = route.rank(device)
        self.roots = tuple(route.members.index(member) for member in route.order)

    def broadcast(self, tensor, src, stream):
        self.comm.broadcast(tensor, src=self.roots[src], stream=stream)


class _GroupWire:
    def __init__(self, comm, cfg, width):
        self.cfg = cfg
        self.rank = comm.rank
        self.helpers = range(1, width)
        self.warm = Transfer(
            comm,
            [(0, cfg.shape(cfg.prefix), "bfloat16")] * cfg.layers + [(rank, (1,), "int64") for rank in self.helpers],
        )
        tokens = 2 * cfg.half
        self._hot = Transfer(
            comm,
            [(0, (tokens,), "int64")]
            + [(rank, cfg.shape(tokens // width), "bfloat16") for rank in range(width)] * cfg.layers
            + [(width - 1, (1, cfg.hidden), "bfloat16")],
        )

    def _prefix(self, layers=None, pages=None):
        import torch
        from g1_split import gather

        checksum = hashlib.sha256()
        prefixes = []
        for i in range(self.cfg.layers):
            payload = gather(layers[i].kv_cache, pages) if self.rank == 0 else None
            kv = self.warm(0, self.cfg.shape(self.cfg.prefix), payload)
            if self.rank != 0:
                prefixes.append(kv)
            checksum.update(kv.cpu().view(torch.int16).numpy())
        for rank in self.helpers:
            ack = torch.full((1,), rank, dtype=torch.int64, device=self.warm.comm.device) if self.rank == rank else None
            if self.warm(rank, (1,), ack).item() != rank:
                raise RuntimeError(f"Missing G5 prefix acknowledgement from rank {rank}")
        return prefixes, checksum.hexdigest()

    def warm_owner(self, layers, pages):
        if self.rank != 0 or len(layers) != self.cfg.layers:
            raise ValueError("G5 prefix owner or layer count mismatch")
        return self._prefix(layers, pages)[1]

    def warm_helper(self):
        if self.rank == 0:
            raise ValueError("G5 owner cannot receive its own prefix")
        return self._prefix()

    @property
    def hot(self):
        if self.warm.calls != len(self.warm.wire):
            raise RuntimeError("Incomplete G5 prefix transfer")
        return self._hot

    def finish(self):
        if self.hot.calls != len(self.hot.wire):
            raise RuntimeError(f"Incomplete G5 append ({self.hot.calls}/{len(self.hot.wire)} broadcasts)")


@contextmanager
def group_link(route, device, port, cfg):
    """Use the configured device ID for rank selection and the visible local NPU for tensors."""
    width = route.width
    rank = route.members.index(device)
    if width not in (2, 4, 8) or not 1024 <= port <= 65535:
        raise ValueError("Invalid G5 width or port")
    if route.tokens != 2 * cfg.half or route.tokens % (width * cfg.block):
        raise ValueError("G5 route disagrees with the block-aligned append layout")

    import torch
    from vllm.distributed.utils import StatelessProcessGroup

    from vllm_ascend.distributed.device_communicators.pyhccl import PyHcclCommunicator

    local = torch.device("npu", torch.npu.current_device())
    group = StatelessProcessGroup.create(host="127.0.0.1", port=port, rank=rank, world_size=width)
    comm = PyHcclCommunicator(group, device=local)
    try:
        if not comm.available or comm.disabled or (comm.rank, comm.world_size) != (rank, width):
            raise RuntimeError(f"Expected an active HCCL link for G5 group {route.members}")
        wire = _GroupWire(_LogicalComm(comm, route, device), cfg, width)
        yield wire
        wire.finish()
    finally:
        comm.close()
