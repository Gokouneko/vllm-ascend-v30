# SPDX-License-Identifier: Apache-2.0
"""HCCL with fixed physical ranks and a new owner-relative wire for each trial."""

from __future__ import annotations

import hashlib
from contextlib import contextmanager

from g1_link import Transfer
from g2_transport import prefix_phases
from g5_sweeps import CHUNK_STEPS


class _LogicalComm:
    """Map logical shard indices to physical ranks without rotating the communicator."""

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
        self._hot = self._new_transfer(cfg)

    def _new_transfer(self, cfg):
        tokens = 2 * cfg.half
        width = 1 + len(self.helpers)
        return Transfer(
            self.warm.comm,
            [(0, (tokens,), "int64")]
            + [(rank, cfg.shape(tokens // width), "bfloat16") for rank in range(width)] * cfg.layers
            + [(width - 1, (1, cfg.hidden), "bfloat16")],
        )

    def _prefix(self, layers=None, pages=None, *, timing=None, prefix_audit=True, prefix_method=None):
        import torch
        from g1_split import gather

        measure = prefix_phases(timing)
        if type(prefix_audit) is not bool:
            raise ValueError("Expected an explicit Boolean prefix audit flag")
        if prefix_method is not None:
            from g514_link import shape_and_count, transfer_prefix

            shape, count = shape_and_count(self.cfg, prefix_method)
            if self.warm.calls:
                raise ValueError("G5.14 prefix already started")
            self.warm = Transfer(
                self.warm.comm,
                [(0, shape, "bfloat16")] * count + [(rank, (1,), "int64") for rank in self.helpers],
            )
            prefixes, checksum = transfer_prefix(self, layers, pages, measure, prefix_audit, prefix_method)
        else:
            checksum = hashlib.sha256() if prefix_audit else None
            prefixes = []
            for i in range(self.cfg.layers):
                with measure("gather"):
                    payload = gather(layers[i].kv_cache, pages) if self.rank == 0 else None
                with measure("broadcast"):
                    kv = self.warm(0, self.cfg.shape(self.cfg.prefix), payload)
                if self.rank != 0:
                    prefixes.append(kv)
                if checksum is not None:
                    with measure("hash"):
                        checksum.update(kv.cpu().view(torch.int16).numpy())
        with measure("ack"):
            for rank in self.helpers:
                ack = (
                    torch.full((1,), rank, dtype=torch.int64, device=self.warm.comm.device)
                    if self.rank == rank
                    else None
                )
                if self.warm(rank, (1,), ack).item() != rank:
                    raise RuntimeError(f"Missing G5 prefix acknowledgement from rank {rank}")
        return prefixes, checksum.hexdigest() if checksum is not None else None

    def warm_owner(self, layers, pages, *, timing=None, prefix_audit=True, prefix_method=None):
        if self.rank != 0 or len(layers) != self.cfg.layers:
            raise ValueError("G5 prefix owner or layer count mismatch")
        return self._prefix(layers, pages, timing=timing, prefix_audit=prefix_audit, prefix_method=prefix_method)[1]

    def warm_helper(self, *, prefix_audit=True, prefix_method=None):
        if self.rank == 0:
            raise ValueError("G5 owner cannot receive its own prefix")
        return self._prefix(prefix_audit=prefix_audit, prefix_method=prefix_method)

    @property
    def hot(self):
        if self.warm.calls != len(self.warm.wire):
            raise RuntimeError("Incomplete G5 prefix transfer")
        return self._hot

    def configure_hot(self, method, *, audit=False):
        from g515_link import HotTransfer

        if self.hot.calls or isinstance(self.hot, HotTransfer):
            raise RuntimeError("Cannot replace an active PCP exchange")
        self._hot = HotTransfer(self.hot, self.cfg, 1 + len(self.helpers), method, audit=audit)

    def configure_chunk(self, cfg, *, chunks, audit):
        """Change only the hot wire between complete steps on the same warm communicator."""
        from g515_link import HotTransfer

        current = self.hot
        if hasattr(self, "_chunk_end"):
            self.finish_step()
        elif current.calls or isinstance(current, HotTransfer):
            raise ValueError("Cannot switch to chunks during an append")
        if (
            type(chunks) is not int
            or chunks not in CHUNK_STEPS.values()
            or chunks != getattr(self, "_chunks", chunks)
            or cfg.prefix != getattr(self, "_chunk_end", self.cfg.prefix)
            or cfg.end > self.cfg.end
            or chunks * cfg.half != self.cfg.half
        ):
            raise ValueError("Expected contiguous PCP chunks of equal size")
        self._hot = HotTransfer(self._new_transfer(cfg), cfg, 1 + len(self.helpers), "gather", audit=audit)
        self._chunks = chunks
        self._chunk_end = cfg.end

    def finish_step(self):
        if self.hot.calls != len(self.hot.wire):
            raise RuntimeError(f"Incomplete G5 append ({self.hot.calls}/{len(self.hot.wire)} broadcasts)")

    def next_branch(self, audit):
        """Start a fresh suffix exchange on the same immutable prefix."""
        if hasattr(self, "_chunk_end"):
            raise ValueError("Cannot branch from a chunked append")
        self.finish_step()
        self._hot = self._new_transfer(self.cfg)
        self.configure_hot("gather", audit=audit)

    def finish(self):
        self.finish_step()
        if hasattr(self, "_chunk_end") and self._chunk_end != self.cfg.end:
            raise RuntimeError("Cannot release a PCP link before the final chunk")


def check_route(route, device, port, cfg):
    width = route.width
    if device not in route.members or width not in (2, 4, 8) or not 1024 <= port <= 65535:
        raise ValueError("Invalid G5 width or port")
    if route.tokens != 2 * cfg.half or route.tokens % (width * cfg.block):
        raise ValueError("G5 route disagrees with the block-aligned append layout")


def open_comm(route, device, port):
    """Use the fixed physical rank for HCCL and the visible local NPU for tensors."""
    import torch
    from vllm.distributed.utils import StatelessProcessGroup

    from vllm_ascend.distributed.device_communicators.pyhccl import PyHcclCommunicator

    local = torch.device("npu", torch.npu.current_device())
    group = StatelessProcessGroup.create(
        host="127.0.0.1", port=port, rank=route.members.index(device), world_size=route.width
    )
    return PyHcclCommunicator(group, device=local)


def fresh_wire(comm, route, device, cfg):
    if (
        not comm.available
        or comm.disabled
        or (comm.rank, comm.world_size) != (route.members.index(device), route.width)
    ):
        raise RuntimeError(f"Expected an active HCCL link for G5 group {route.members}")
    return _GroupWire(_LogicalComm(comm, route, device), cfg, route.width)


@contextmanager
def group_link(route, device, port, cfg):
    """Original G5 lifetime. Create and close a communicator in every trial."""
    check_route(route, device, port, cfg)
    comm = open_comm(route, device, port)
    try:
        wire = fresh_wire(comm, route, device, cfg)
        yield wire
        wire.finish()
    finally:
        comm.close()
