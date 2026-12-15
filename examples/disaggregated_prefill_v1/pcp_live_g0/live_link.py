# SPDX-License-Identifier: Apache-2.0
"""Single dedicated HCCL group. Only known synthetic BF16 values cross this link."""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

LAYERS = 28
LAYER_ELEMENTS = 2048 * 2 * 8 * 128
MIB = 1024 * 1024


def save(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, indent=2, default=str) + "\n")
    temp.replace(path)


def stack():
    import torch
    import torch_npu  # noqa: F401
    from vllm.distributed.utils import StatelessProcessGroup

    from vllm_ascend.distributed.device_communicators.pyhccl import PyHcclCommunicator

    for cls, method in [
        (StatelessProcessGroup, "create"),
        (PyHcclCommunicator, "broadcast"),
        (PyHcclCommunicator, "close"),
    ]:
        if not callable(getattr(cls, method, None)):
            raise RuntimeError(f"verify installed API: {cls.__name__}.{method}")
    return torch, StatelessProcessGroup, PyHcclCommunicator


def open_comm(rank, port):
    torch, pg_cls, comm_cls = stack()
    device = torch.device("npu", torch.npu.current_device())
    pg = pg_cls.create(host="127.0.0.1", port=port, rank=rank, world_size=2)
    comm = comm_cls(pg, device=device)
    if not comm.available or comm.disabled or (comm.rank, comm.world_size) != (rank, 2):
        raise RuntimeError("Expected an available two-rank PyHcclCommunicator")
    return comm


def exchange(comm, forward):
    """Both ranks complete the identical collective sequence before reporting mismatches."""
    import torch

    stream = torch.npu.current_stream()
    buf = torch.empty((LAYERS, LAYER_ELEMENTS), dtype=torch.bfloat16, device=comm.device)
    received = 0
    bad = []
    for i in range(LAYERS):
        row = buf[i]
        row.fill_(i + 1 if comm.rank == 0 else -1)
        comm.broadcast(row, src=0, stream=stream)
    stream.synchronize()
    if comm.rank == 1:
        for i in range(LAYERS):
            if not bool((buf[i] == i + 1).all().item()):
                bad.append(i)
        received += buf.numel() * buf.element_size()

    # D executes its original, unsplit batch while the independent group is live.
    # H has no model. It sends the acknowledgement buffer in a single collective.
    result = forward()
    for i in range(LAYERS):
        buf[i].fill_(70 + i if comm.rank == 1 else -2)
    comm.broadcast(buf, src=1, stream=stream)
    stream.synchronize()
    if comm.rank == 0:
        for i in range(LAYERS):
            if not bool((buf[i] == 70 + i).all().item()):
                bad.append(i)
        received += buf.numel() * buf.element_size()
    if bad or received != 224 * MIB:
        raise RuntimeError(f"rank {comm.rank}: mismatches {bad}, received {received} bytes")
    return result, received // MIB


def helper(folder, port):
    torch, _, _ = stack()
    torch.npu.set_device(0)
    if torch.distributed.is_initialized():
        raise RuntimeError("Unexpected default process group on H")
    state = dict(pid=os.getpid(), visible=os.environ["ASCEND_RT_VISIBLE_DEVICES"], device=torch.npu.current_device())
    save(folder / "ready.json", state)
    deadline = time.monotonic() + 900
    while not (folder / "open.json").exists():
        if time.monotonic() > deadline:
            raise TimeoutError("D did not select a measured 4096-token batch")
        time.sleep(0.05)
    comm = open_comm(1, port)
    try:
        _, state["received_mib"] = exchange(comm, lambda: None)
    finally:
        comm.close()
    if torch.distributed.is_initialized():
        raise RuntimeError("H changed the default group")
    save(folder / "helper.json", state)


if __name__ == "__main__":
    helper(Path(sys.argv[1]), int(sys.argv[2]))
