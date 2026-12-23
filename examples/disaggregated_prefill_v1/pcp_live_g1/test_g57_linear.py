# SPDX-License-Identifier: Apache-2.0
"""Check G5.7 weight slices, K ordering, FP32 reduction and kernel launches without an NPU."""

import sys
import unittest
from contextlib import ExitStack
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import g55_linear
import torch
from g57_linear import linear_for
from test_g55_linear import Projection


class Kernel:
    def __init__(self):
        self.calls = []

    def __getitem__(self, grid):
        def launch(*, a_ptr, b_ptr, c_ptr, **params):
            self.calls.append((grid, a_ptr, b_ptr, c_ptr, params))
            c_ptr.copy_(a_ptr.float() @ b_ptr.float().t())

        return launch


class TestG57Linear(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        self.kernel = Kernel()
        self.props = Mock(return_value={"num_vectorcore": 48})
        driver = NS(active=NS(utils=NS(get_device_properties=self.props)))
        triton = NS(runtime=NS(driver=driver), cdiv=lambda a, b: (a + b - 1) // b)
        source = NS(triton=triton, linear_persistent_kernel=self.kernel)
        stack.enter_context(patch.dict(sys.modules, {"g55_triton": source}))
        self.backend = stack.enter_context(patch.object(g55_linear, "load_backend"))
        self.backend.return_value = NS(__module__="g55_triton")
        stack.enter_context(patch.object(torch, "npu", NS(current_device=lambda: 7), create=True))

    def test_output_channels_stay_in_weight_order(self):
        x = torch.arange(12).reshape(3, 4).bfloat16()
        for n in (2048, 12288):
            weight = (torch.arange(n * 4).reshape(n, 4) % 17).bfloat16()
            expected = (x.float() @ weight.float().t()).bfloat16()
            sizes = (n, 1024) if n == 2048 else (n, 1024, 2048, 4096, 6144)
            for size in sizes:
                name = "nd" if size == n else f"n{size}"
                with (
                    self.subTest(n=n, name=name),
                    patch(
                        "torch.nn.functional.linear", side_effect=lambda a, w: (a.float() @ w.float().t()).bfloat16()
                    ) as native,
                ):
                    result = linear_for(name)(x, weight)
                    self.assertTrue(torch.equal(expected, result))
                    self.assertEqual(native.call_count, n // size)
                    for i, call in enumerate(native.call_args_list):
                        a, w = call.args
                        self.assertIs(a, x)
                        self.assertEqual(w.shape, (size, 4))
                        self.assertEqual(w.storage_offset(), i * size * 4)
        self.backend.assert_not_called()

    def test_split_k_launches_use_input_strides_and_reuse_one_partial(self):
        m, k, n = 1032, 2048, 5
        x = torch.ones((m, k), dtype=torch.bfloat16)
        weight = torch.ones((n, k), dtype=x.dtype)
        for parts in (2, 4):
            self.kernel.calls.clear()
            result = linear_for(f"splitk{parts}")(x, weight)
            self.assertEqual(result.dtype, x.dtype)
            self.assertTrue(torch.equal(result, torch.full((m, n), k, dtype=x.dtype)))
            self.assertEqual(len(self.kernel.calls), parts)
            first, scratch = [r[3] for r in self.kernel.calls[:2]]
            self.assertNotEqual(first.data_ptr(), scratch.data_ptr())
            for i, (grid, a, w, y, params) in enumerate(self.kernel.calls):
                self.assertEqual(grid, (24,))
                self.assertIs(y, scratch if i else first)
                self.assertEqual(y.dtype, torch.float32)
                self.assertEqual(y.shape, (m, n))
                self.assertEqual(a.shape, (m, k // parts))
                self.assertEqual(w.shape, (n, k // parts))
                self.assertEqual(a.storage_offset(), i * (k // parts))
                self.assertEqual(w.storage_offset(), i * (k // parts))
                self.assertEqual(
                    params,
                    dict(
                        M=m,
                        N=n,
                        K=k // parts,
                        stride_am=k,
                        stride_ak=1,
                        stride_bn=k,
                        stride_bk=1,
                        stride_cm=n,
                        stride_cn=1,
                        BLOCK_M=128,
                        BLOCK_N=128,
                        BLOCK_K=128,
                        NUM_BLOCKS_M=9,
                        NUM_BLOCKS_N=1,
                        GRID_SIZE=24,
                    ),
                )
        self.props.assert_called_with(7)
        self.backend.assert_called_with("triton")

    def test_rounding_only_after_last_partial(self):
        x = torch.ones(1, 8, dtype=torch.bfloat16)
        for parts in (2, 4):
            # 257 would round to 256 in BF16. The next partition cancels 256.
            w = torch.zeros_like(x)
            w[0, 0] = 256
            w[0, 1] = 1
            w[0, 8 // parts] = -256
            self.assertEqual(linear_for(f"splitk{parts}")(x, w).item(), 1)
        # Ordered FP32 addition yields 1. Pairwise addition at these values would yield 0.
        w = torch.tensor([[2**25, 0, 1, 0, -(2**25), 0, 1, 0]], dtype=x.dtype)
        self.assertEqual(linear_for("splitk4")(x, w).item(), 1)

    def test_projection_adapter_and_invalid_calls(self):
        x = torch.ones(3, 4, dtype=torch.bfloat16)
        with patch.object(g55_linear, "_nd", lambda t: t.contiguous()):
            layer = Projection(False, False, True)
            result, bias = g55_linear.make_linear(layer, linear_for("splitk2"))(x)
            self.assertIsNone(bias)
            self.assertTrue(torch.equal(result, (x.float() @ layer.weight.float().t()).bfloat16()))
        with self.assertRaisesRegex(ValueError, "Unknown"):
            linear_for("splitk8")
        with self.assertRaisesRegex(ValueError, "N partitions"):
            linear_for("n1024")(x, x)
        with self.assertRaisesRegex(ValueError, "K partitions"):
            linear_for("splitk2")(x.t(), x.t())
        for bad in (x[:0], x.t(), x.unsqueeze(0), x.float()):
            with self.assertRaisesRegex(ValueError, "BF16"):
                linear_for("nd")(x, bad)
        with self.assertRaisesRegex(ValueError, "without bias"):
            linear_for("splitk4")(x, x, torch.ones(3))
        self.backend.side_effect = RuntimeError("no kernel")
        with self.assertRaisesRegex(RuntimeError, "no kernel"):
            linear_for("splitk2")(x, x)
