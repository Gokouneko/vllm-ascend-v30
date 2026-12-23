# SPDX-License-Identifier: Apache-2.0
"""Replay the G5.5 Triton GEMM with fixed M/N tiles and a controlled reduction block."""

import importlib

import g55_linear
from g1_verify import require

BLOCKS = (64, 128, 256)
BLOCK_M = 128
BLOCK_N = 128


def fixed_linear(block_k):
    """Build a bias-free BF16 linear(x[M,K], weight[N,K]) for preflight and mixed-step replay."""
    import torch

    require(type(block_k) is int and block_k in BLOCKS, "Invalid G5.6 BLOCK_K")
    # Resolve the kernel from the same module G5.5 selected (pinned archive or installed plugin).
    source = importlib.import_module(g55_linear.load_backend("triton").__module__)
    triton = source.triton
    kernel = source.linear_persistent_kernel

    def linear(x, weight, bias=None):
        require(
            bias is None
            and x.ndim == weight.ndim == 2
            and x.shape[1] == weight.shape[1]
            and x.dtype == weight.dtype == torch.bfloat16
            and x.device == weight.device
            and min(*x.shape, weight.shape[0]) > 0,
            "Expected G5.6 BF16 [M,K] and [N,K] without bias",
        )
        m, k = x.shape
        n = weight.shape[0]
        props = triton.runtime.driver.active.utils.get_device_properties(torch.npu.current_device())
        grid_size = props["num_vectorcore"] // 2
        require(grid_size > 0, "Invalid G5.6 NPU grid")
        # The existing kernel masks the last tile. Its input and output both retain exactly M rows.
        y = torch.zeros((m, n), dtype=x.dtype, device=x.device)
        kernel[(grid_size,)](
            a_ptr=x,
            b_ptr=weight,
            c_ptr=y,
            M=m,
            N=n,
            K=k,
            stride_am=x.stride(0),
            stride_ak=x.stride(1),
            stride_bn=weight.stride(0),
            stride_bk=weight.stride(1),
            stride_cm=y.stride(0),
            stride_cn=y.stride(1),
            BLOCK_M=BLOCK_M,
            BLOCK_N=BLOCK_N,
            BLOCK_K=block_k,
            NUM_BLOCKS_M=triton.cdiv(m, BLOCK_M),
            NUM_BLOCKS_N=triton.cdiv(n, BLOCK_N),
            GRID_SIZE=grid_size,
        )
        return y

    return linear


def make_tiled(module, block_k):
    """Bind one local projection, preserving G5.5 TP checks, ND conversion and output contract."""
    require(module.bias is None, "G5.6 requires a bias-free projection")
    return g55_linear.make_linear(module, fixed_linear(block_k))
