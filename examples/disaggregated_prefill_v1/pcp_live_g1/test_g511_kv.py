# SPDX-License-Identifier: Apache-2.0
"""Compare exact per-tensor and batched append readback on noncontiguous CPU pages."""

from contextlib import ExitStack
from unittest.mock import patch

import torch
from g2_bootstrap import engine
from test_g2_layout import CFG, MixedLayoutFixture

EXEC = engine("execution")


class TestBatchedReadback(MixedLayoutFixture):
    def setUp(self):
        super().setUp()
        self.pages = self.mixed().pages
        self.written = []
        for i, layer in enumerate(self.layers):
            cache = layer.kv_cache
            cache.copy_(torch.arange(cache.numel()).reshape(cache.shape) + i)
            self.written.append([pool[[8, 9, 11, 10]].flatten(0, 1) for pool in cache])

    def test_one_host_read_for_all_layers(self):
        self.layers[0].kv_cache[:, 1].fill_(float("nan"))  # Unrelated prefix block.
        EXEC.verify_append(self.layers, self.pages, self.written, CFG)
        copies, cpu = [], torch.Tensor.cpu

        def read(tensor):
            copies.append((tensor.shape, tensor.dtype))
            return cpu(tensor)

        with ExitStack() as stack:
            stack.enter_context(patch.object(torch.Tensor, "cpu", read))
            for obj, name in ((torch, "equal"), (torch.Tensor, "item"), (torch.Tensor, "__bool__")):
                stack.enter_context(patch.object(obj, name, side_effect=AssertionError("early host check")))
            EXEC.verify_append_batched(self.layers, self.pages, self.written, CFG)
        self.assertEqual(copies, [((2 * CFG.layers,), torch.bool)])

    def test_reject_wrong_pages_and_corruption_in_either_cache(self):
        wrong = self.pages.clone()
        wrong[-2:] = wrong[-2:].flip(0)
        for verify in (EXEC.verify_append, EXEC.verify_append_batched):
            with self.assertRaisesRegex(RuntimeError, "Layer 0 append KV readback mismatch"):
                verify(self.layers, wrong, self.written, CFG)
            for layer, kind in ((0, 0), (1, 1)):
                with self.subTest(verify=verify, layer=layer, kind=kind):
                    slot = self.layers[layer].kv_cache[kind, 10, -1, 0, -1]
                    original = slot.clone()
                    slot.zero_()
                    with self.assertRaisesRegex(RuntimeError, f"Layer {layer} append KV readback mismatch"):
                        verify(self.layers, self.pages, self.written, CFG)
                    slot.copy_(original)

    def test_nonfinite_comparison_matches_equal(self):
        for value in (float("inf"), float("nan")):
            self.layers[1].kv_cache[0, 8, 0, 0, 0] = self.written[1][0][0, 0, 0] = value
            for verify in (EXEC.verify_append, EXEC.verify_append_batched):
                if value == float("inf"):
                    verify(self.layers, self.pages, self.written, CFG)
                else:
                    with self.assertRaisesRegex(RuntimeError, "Layer 1 append KV readback mismatch"):
                        verify(self.layers, self.pages, self.written, CFG)

    def test_reject_incomplete_or_incompatible_evidence(self):
        key, value = self.written[0]
        key.zero_()
        self.layers[0].kv_cache[0].zero_()
        for bad, reason in (
            (self.written[:1], "Missing append"),
            ([(key,), self.written[1]], "Missing K or V"),
            ([(key[:1], value), self.written[1]], "shape"),
            ([(key.float(), value), self.written[1]], "dtype"),
            ([(key.to("meta"), value), self.written[1]], "device"),
        ):
            with self.subTest(reason=reason), self.assertRaisesRegex(RuntimeError, reason):
                EXEC.verify_append_batched(self.layers, self.pages, bad, CFG)
