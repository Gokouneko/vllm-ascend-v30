# SPDX-License-Identifier: Apache-2.0
"""Check the local projection adapters with CPU doubles of the optional NPU kernels."""

import sys
import unittest
from types import SimpleNamespace as NS
from unittest.mock import patch

import g55_linear
import torch
from g1_split import temporary_method


class AscendUnquantizedLinearMethod:
    pass


class Projection(torch.nn.Module):
    tp_size, custom_op = 1, None
    quant_method = AscendUnquantizedLinearMethod()
    output_size, input_size = 3, 4

    def __init__(self, bias, skip, pair):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.arange(12).reshape(3, 4).bfloat16())
        self.bias = torch.nn.Parameter(torch.arange(3).bfloat16()) if bias else None
        self.skip_bias_add, self.return_bias = skip, pair

    def forward(self, x):
        raise AssertionError("Unexpected native dispatch")


class TestG55Linear(unittest.TestCase):
    def test_projection_uses_only_local_rows_and_preserves_bias_contract(self):
        x = torch.arange(20).reshape(4, 5).t().bfloat16()
        for backend in ("ascendc", "triton"):
            for bias, skip, pair in ((False, False, True), (True, True, True), (True, False, False)):
                with self.subTest(backend=backend, bias=bias, skip=skip, pair=pair):
                    layer = Projection(bias, skip, pair)
                    weight = layer.weight.detach().clone()
                    expected = (x.float() @ weight.float().t()).bfloat16()
                    if bias and not skip:
                        expected += layer.bias.detach()
                    calls = []

                    def mm(a, b, calls=calls):
                        calls.append(("ascendc", len(a)))
                        return (a.float() @ b.float()).bfloat16()

                    def linear(a, w, b, calls=calls):
                        calls.append(("triton", len(a)))
                        y = (a.float() @ w.float().t()).bfloat16()
                        return y if b is None else y + b

                    g55_linear.load_backend.cache_clear()
                    self.addCleanup(g55_linear.load_backend.cache_clear)
                    stubs = {
                        "g55_triton": NS(linear_batch_invariant=linear),
                        "vllm.triton_utils": NS(HAS_TRITON=True),
                        "vllm_ascend.ops.triton.batch_invariant.matmul": NS(linear_batch_invariant=linear),
                        "batch_invariant_ops": NS(),
                    }
                    with (
                        patch.dict(sys.modules, stubs),
                        patch.object(torch.ops, "batch_invariant_ops", NS(npu_mm_batch_invariant=mm)),
                        patch.object(g55_linear, "_nd", lambda tensor: tensor.contiguous()),
                        temporary_method(layer, "forward", g55_linear.make_linear(layer, backend)),
                    ):
                        outputs = []
                        for part in x.split((3, 2)):
                            y = layer(part)
                            if pair:
                                y, auxiliary = y
                                self.assertIs(auxiliary, layer.bias if skip else None)
                            outputs.append(y)
                    self.assertTrue(torch.equal(torch.cat(outputs), expected))
                    self.assertEqual(calls, [(backend, 3), (backend, 2)])
                    self.assertNotIn("forward", vars(layer))
                    self.assertTrue(torch.equal(layer.weight, weight))

    def test_private_format_is_explicitly_unpacked(self):
        storage = NS(device=NS(type="npu"), fmt=29)
        plain = torch.arange(12).reshape(4, 3).t()
        npu = NS(
            get_npu_format=lambda t: t.fmt if t is storage else 2,
            npu_format_cast=lambda t, fmt: plain if t is storage and fmt == 2 else storage,
        )
        with patch.dict(sys.modules, {"torch_npu": npu}):
            y = g55_linear._nd(storage)
            self.assertTrue(y.is_contiguous())
            self.assertTrue(torch.equal(y, plain))

    def test_reject_unsupported_projections_and_missing_kernels(self):
        layer = Projection(False, False, True)
        for field, value in (("tp_size", 2), ("custom_op", object()), ("quant_method", object())):
            with patch.object(layer, field, value), self.assertRaisesRegex(ValueError, "single-rank"):
                g55_linear.make_linear(layer, "ascendc")
        with patch.dict(sys.modules, {"vllm.triton_utils": NS(HAS_TRITON=False), "batch_invariant_ops": None}):
            for backend in ("ascendc", "triton"):
                with self.assertRaisesRegex(RuntimeError, "unavailable"):
                    g55_linear.make_linear(layer, backend)
        with self.assertRaisesRegex(ValueError, "weight"):
            g55_linear.make_linear(layer.float(), "triton")
