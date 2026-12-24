# SPDX-License-Identifier: Apache-2.0
"""One HcclAllGather per layer on the existing physical PCP communicator."""

from __future__ import annotations

import ctypes
import hashlib


def preflight():
    """Resolve the API before starting services. Actual workers reuse their own HCCL library."""
    from vllm_ascend.distributed.device_communicators.pyhccl_wrapper import HCCLLibrary

    _resolve(HCCLLibrary())


def _resolve(hccl):
    """Set the CANN signature without mutating the existing PyHCCL function table."""
    import torch

    from vllm_ascend.distributed.device_communicators.pyhccl_wrapper import (
        aclrtStream_t,
        buffer_type,
        hcclComm_t,
        hcclDataType_t,
        hcclDataTypeEnum,
        hcclResult_t,
    )

    try:
        # CDLL indexing gives this experiment a private function object and signature.
        gather = hccl.lib["HcclAllGather"]
    except (AttributeError, KeyError) as exc:
        raise RuntimeError("G5.17 requires HcclAllGather on the active HCCL library") from exc
    gather.restype = hcclResult_t
    gather.argtypes = [buffer_type, buffer_type, ctypes.c_uint64, hcclDataType_t, hcclComm_t, aclrtStream_t]
    return gather, hcclDataTypeEnum.from_torch(torch.bfloat16)


def _bind(comm):
    from vllm_ascend.distributed.device_communicators.pyhccl_wrapper import aclrtStream_t, buffer_type

    gather, dtype = _resolve(comm.hccl)

    def submit(send, recv, stream):
        if not comm.available or comm.disabled or not comm.comm:
            raise RuntimeError("Inactive G5.17 HCCL communicator")
        comm.hccl.HCCL_CHECK(
            gather(
                buffer_type(send.data_ptr()),
                buffer_type(recv.data_ptr()),
                send.numel(),
                dtype,
                comm.comm,
                aclrtStream_t(stream.npu_stream),
            )
        )

    return submit


class AllGather:
    """Return zero-copy views in owner-relative order after the caller's trailing stream fence."""

    def __init__(self, logical, width, audit):
        self.roots = logical.roots
        self.rank = logical.rank
        comm = logical.comm
        if (
            len(self.roots) != width
            or sorted(self.roots) != list(range(width))
            or comm.world_size != width
            or self.roots[self.rank] != comm.rank
            or logical.device != comm.device
        ):
            raise ValueError("Invalid G5.17 physical rank mapping")
        self._submit = _bind(comm)
        self.calls = 0
        self.digest = hashlib.sha256() if audit else None

    def submit(self, send, recv, stream):
        self._submit(send, recv, stream)
        self.calls += 1

    def unpack(self, send, recv):
        physical = recv.unbind(0)
        parts = [physical[root] for root in self.roots]
        if self.digest is not None:
            import torch

            # Keep the original BF16 bits (including signed zeros). Every rank hashes
            # all shards in logical order before causal attention truncates the list.
            host = recv.cpu().view(torch.int16)
            if not torch.equal(host[self.roots[self.rank]], send.cpu().view(torch.int16)):
                raise RuntimeError("G5.17 AllGather changed the local KV shard")
            for root in self.roots:
                self.digest.update(host[root].numpy())
        return parts
