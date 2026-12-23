# SPDX-License-Identifier: Apache-2.0
"""Exercise layer-zero snapshots on the real mixed forward and owner-relative group order."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from copy import deepcopy
from types import SimpleNamespace as NS
from unittest.mock import patch

import torch
from g1_split import temporary_method
from g2_bootstrap import engine
from g11_trace import fingerprint
from g54_probe import FIELDS, compare, layer_zero
from test_g2_execution import MixedModelFixture, cpu_mixed
from test_g2_layout import CFG
from test_g5_execution import GROUP, cpu_wires

GROUPS = engine("groups")
PAD = engine("projection").padded_projection


class TestLayerZero(MixedModelFixture):
    def setUp(self):
        super().setUp()
        self.native = GROUPS.FixedGroups(range(4), {}, CFG.block).route(3, 2 * CFG.half)

    def reference(self, width):
        with ExitStack() as stack:
            for layer in self.layers:
                stack.enter_context(temporary_method(layer, "forward", lambda q, k, v: q))
            with layer_zero(self.model, self.native, 0, 2, width) as probe:
                self.model(self.ids, self.positions)
            return probe.result()

    def run_group(self, width):
        route = GROUPS.FixedGroups(range(4), {2 * CFG.half: width}, CFG.block).route(3, 2 * CFG.half)
        wires = cpu_wires(route, CFG)
        models = [deepcopy(self.model) for _ in range(width)]

        def observe(rank):
            wire, model = wires[rank], models[rank]
            layers = [block.self_attn.attn for block in model.model.layers]
            if rank:
                prefixes, _ = wire.warm_helper()
            else:
                wire.warm_owner(layers, self.layout.pages[: CFG.prefix // CFG.block])
            qkv = model.model.layers[0].self_attn.qkv_proj
            original = qkv.forward

            def padded(x):
                return PAD(original, x, len(self.ids), 2 + rank * route.shard if rank else 0)

            with temporary_method(qkv, "forward", padded), layer_zero(model, route, rank, 2, width) as probe:
                if rank:
                    GROUP.helper_forward(
                        model, wire.hot, CFG, width, rank, prefixes, lambda _: None, attention=cpu_mixed
                    )
                else:
                    step = GROUP.GroupForward(self.layout, wire.hot, CFG, width, attention=cpu_mixed)
                    step.run(layers, model, self.ids, self.positions, (), {}, lambda _: None)
            wire.finish()
            return probe.result()

        npu = NS(current_stream=lambda: NS(synchronize=lambda: None))
        with patch.object(torch, "npu", npu, create=True), ThreadPoolExecutor(max_workers=width) as pool:
            return list(pool.map(observe, range(width)))

    def test_padded_group_inside_hooks_and_receipt_validation(self):
        for width in (2, 4):
            with self.subTest(width=width):
                reference = self.reference(width)
                parts = self.run_group(width)
                same = dict.fromkeys(FIELDS, True)
                expected = dict(shards=[same] * width, decode=[same] * 2)
                self.assertEqual(compare(reference, parts, width, 2), expected)
                self.assertEqual(compare(reference, [reference], width, 2), expected)
                with self.assertRaisesRegex(ValueError, "rank"):
                    compare(reference, parts[::-1], width, 2)
                with self.assertRaises(ValueError):
                    compare(reference, parts[:-1], width, 2)
                parts[0]["decode"].reverse()
                parts[-1]["shards"][0]["k"] = "0" * 64
                delta = compare(reference, parts, width, 2)
                self.assertFalse(delta["decode"][0]["qkv_in"])
                self.assertEqual(delta["shards"][-1], dict(same, k=False))
                parts[-1]["shards"][0]["k"] = "bad"
                with self.assertRaisesRegex(ValueError, "fingerprints"):
                    compare(reference, parts, width, 2)

    def test_snapshot_precedes_in_place_changes_and_handles_tuple(self):
        a = self.model.model.layers[0].self_attn
        x = torch.arange(80, dtype=torch.bfloat16).reshape(10, 8)
        expected = x.clone()

        def project(y):
            return y.add_(1), None

        with (
            temporary_method(a.qkv_proj, "forward", project),
            temporary_method(a.attn, "forward", lambda q, k, v: k.zero_()),
            layer_zero(self.model, self.native, 0, 2, 2) as probe,
        ):
            y, _ = a.qkv_proj(x)
            k, v = y.chunk(2, dim=-1)
            a.attn(y, k.add_(2), v)
            v.zero_()
        receipt = probe.result()
        original = expected[2:6]
        self.assertEqual(
            receipt["shards"][0],
            dict(
                qkv_in=fingerprint(original),
                qkv_out=fingerprint(original + 1),
                k=fingerprint(original[:, :4] + 3),
                v=fingerprint(original[:, 4:] + 1),
            ),
        )

    def test_repeated_or_missing_hooks_do_not_leave_live_observers(self):
        a = self.model.model.layers[0].self_attn
        x = torch.zeros(10, 8, dtype=torch.bfloat16)
        with self.assertRaisesRegex(ValueError, "duplicate"), layer_zero(self.model, self.native, 0, 2, 2):
            a.qkv_proj(x)
            a.qkv_proj(x)
        with layer_zero(self.model, self.native, 0, 2, 2) as probe:
            a.qkv_proj(x)
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            probe.result()
        self.assertIs(a.qkv_proj(x), x)
