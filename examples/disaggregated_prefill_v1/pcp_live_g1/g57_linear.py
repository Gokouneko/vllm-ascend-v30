# SPDX-License-Identifier: Apache-2.0
"""Replay ND projections with independent output-channel and accumulation controls."""

import importlib

import g55_linear
from g1_verify import require
from g56_tile import BLOCK_M, BLOCK_N

N_WIDTHS = {f"n{n}": n for n in (1024, 2048, 4096, 6144)}
K_PARTS = {"splitk2": 2, "splitk4": 4}
BLOCK_K = 128


def _split_k(x, weight, parts):
    import torch

    m, k = x.shape
    n = weight.shape[0]
    require(k % parts == 0, "G5.7 requires equal K partitions")
    size = k // parts
    source = importlib.import_module(g55_linear.load_backend("triton").__module__)
    triton = source.triton
    props = triton.runtime.driver.active.utils.get_device_properties(torch.npu.current_device())
    grid = props["num_vectorcore"] // 2
    require(grid > 0, "Invalid G5.7 NPU grid")
    launch = source.linear_persistent_kernel[(grid,)]

    # The kernel stores its FP32 accumulator into c_ptr. Keep that precision across partitions.
    acc = torch.empty((m, n), dtype=torch.float32, device=x.device)
    partial = torch.empty_like(acc)
    for start in range(0, k, size):
        target = partial if start else acc
        a = x.narrow(1, start, size)
        w = weight.narrow(1, start, size)
        launch(
            a_ptr=a,
            b_ptr=w,
            c_ptr=target,
            M=m,
            N=n,
            K=size,
            stride_am=a.stride(0),
            stride_ak=a.stride(1),
            stride_bn=w.stride(0),
            stride_bk=w.stride(1),
            stride_cm=target.stride(0),
            stride_cn=target.stride(1),
            BLOCK_M=BLOCK_M,
            BLOCK_N=BLOCK_N,
            BLOCK_K=BLOCK_K,
            NUM_BLOCKS_M=triton.cdiv(m, BLOCK_M),
            NUM_BLOCKS_N=triton.cdiv(n, BLOCK_N),
            GRID_SIZE=grid,
        )
        if start:
            acc.add_(partial)
    del partial, target
    return acc.to(torch.bfloat16)


def linear_for(name):
    """Build a bias-free BF16 candidate for g55_linear.make_linear or direct preflight."""
    import torch
    import torch.nn.functional as F

    require(name == "nd" or name in N_WIDTHS or name in K_PARTS, f"Unknown G5.7 operator {name!r}")

    def linear(x, weight, bias=None):
        require(
            bias is None
            and x.ndim == weight.ndim == 2
            and x.shape[1] == weight.shape[1]
            and min(*x.shape, weight.shape[0]) > 0
            and x.device == weight.device
            and x.dtype == weight.dtype == torch.bfloat16,
            "Expected G5.7 BF16 [M,K] and [N,K] without bias",
        )
        if name == "nd":
            return F.linear(x, weight)
        if name in N_WIDTHS:
            width = N_WIDTHS[name]
            require(len(weight) > width and len(weight) % width == 0, "G5.7 requires multiple equal N partitions")
            return torch.cat([F.linear(x, w) for w in weight.split(width, dim=0)], dim=1)
        return _split_k(x, weight, K_PARTS[name])

    return linear
