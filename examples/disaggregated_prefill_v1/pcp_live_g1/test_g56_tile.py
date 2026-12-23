# SPDX-License-Identifier: Apache-2.0
"""Check G5.6 launch shapes, strides, tile counts and output contracts with a CPU kernel double."""

import sys
import unittest
from contextlib import ExitStack
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import g55_linear
import torch
from g56_tile import BLOCKS, fixed_linear, make_tiled
from test_g55_linear import Projection


class Kernel:
    def __init__(self):
        self.calls = []

    def __getitem__(self, grid):
        def launch(*, a_ptr, b_ptr, c_ptr, **params):
            self.calls.append((grid, a_ptr.shape, b_ptr.shape, c_ptr.shape, params))
            c_ptr.copy_(a_ptr.float() @ b_ptr.float().t())

        return launch


class TestG56Tile(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        self.kernel = Kernel()
        self.properties = Mock(return_value={"num_vectorcore": 48})
        driver = NS(active=NS(utils=NS(get_device_properties=self.properties)))
        triton = NS(runtime=NS(driver=driver), cdiv=lambda m, n: (m + n - 1) // n)
        self.source = NS(triton=triton, linear_persistent_kernel=self.kernel)
        self.backend = stack.enter_context(patch.object(g55_linear, "load_backend"))
        self.backend.return_value = NS(__module__="g55_triton")
        self.modules = stack.enter_context(patch.dict(sys.modules, {"g55_triton": self.source}))
        stack.enter_context(patch.object(torch, "npu", NS(current_device=lambda: 7), create=True))
        stack.enter_context(patch.object(g55_linear, "_nd", lambda t: t.contiguous()))

    def test_real_row_counts_and_both_return_contracts(self):
        self.assertEqual(BLOCKS, (64, 128, 256))
        for pair in (False, True):
            projection = Projection(False, False, pair)
            for block_k in BLOCKS:
                forward = make_tiled(projection, block_k)
                for m, blocks in ((1024, 8), (1032, 9), (2056, 17), (4104, 33)):
                    x = torch.arange(m * 4).reshape(4, m).t().bfloat16()
                    output = forward(x)
                    if pair:
                        output, bias = output
                        self.assertIsNone(bias)
                    expected = (x.float() @ projection.weight.float().t()).bfloat16()
                    self.assertTrue(torch.equal(output, expected))
                    grid, xs, ws, ys, params = self.kernel.calls[-1]
                    self.assertEqual((grid, xs, ws, ys), ((24,), (m, 4), (3, 4), (m, 3)))
                    self.assertEqual(
                        params,
                        dict(
                            M=m,
                            N=3,
                            K=4,
                            stride_am=4,
                            stride_ak=1,
                            stride_bn=4,
                            stride_bk=1,
                            stride_cm=3,
                            stride_cn=1,
                            BLOCK_M=128,
                            BLOCK_N=128,
                            BLOCK_K=block_k,
                            NUM_BLOCKS_M=blocks,
                            NUM_BLOCKS_N=1,
                            GRID_SIZE=24,
                        ),
                    )
        self.assertEqual(len(self.kernel.calls), 24)
        self.properties.assert_called_with(7)

    def test_preflight_callable_uses_same_kernel_and_strides(self):
        name = "vllm_ascend.ops.triton.batch_invariant.matmul"
        self.modules[name] = self.source
        self.modules["g55_triton"] = None
        self.backend.return_value = NS(__module__=name)
        x = torch.ones(256, 8, dtype=torch.bfloat16).t()
        w = torch.ones(256, 129, dtype=torch.bfloat16).t()
        result = fixed_linear(128)(x, w)
        self.backend.assert_called_once_with("triton")
        self.assertEqual(result.shape, (8, 129))
        self.assertTrue(torch.equal(result, torch.full_like(result, 256)))
        params = self.kernel.calls[-1][-1]
        self.assertEqual((params["NUM_BLOCKS_M"], params["NUM_BLOCKS_N"]), (1, 2))
        self.assertEqual((params["stride_am"], params["stride_ak"]), x.stride())
        self.assertEqual((params["stride_bn"], params["stride_bk"]), w.stride())

    def test_invalid_launch_does_not_fall_back(self):
        for k in (32, 64.0, 512):
            with self.assertRaisesRegex(ValueError, "BLOCK_K"):
                fixed_linear(k)
        with self.assertRaisesRegex(ValueError, "bias-free"):
            make_tiled(Projection(True, False, False), 64)
        projection = Projection(False, False, True)
        projection.tp_size = 2
        with self.assertRaisesRegex(ValueError, "single-rank"):
            make_tiled(projection, 128)
        fn = fixed_linear(256)
        x = torch.ones(2, 4, dtype=torch.bfloat16)
        for bad in (x.float(), x[:0], x.t(), x.unsqueeze(0)):
            with self.assertRaises(ValueError):
                fn(bad, x)
        self.properties.return_value = {"num_vectorcore": 0}
        with self.assertRaisesRegex(ValueError, "grid"):
            fn(x, x)
        self.assertFalse(self.kernel.calls)
