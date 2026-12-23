# SPDX-License-Identifier: Apache-2.0
"""Exercise the scoped G5.5 bindings together with padding receipts and logical shard probes."""

import importlib
from contextlib import ExitStack, redirect_stdout
from copy import deepcopy
from io import StringIO
from unittest.mock import patch

import torch
from g1_split import temporary_method
from g2_bootstrap import engine
from g54_plan import MODULES as PADDED
from g54_probe import compare
from g55_check import exercise
from g55_ops import operators
from g55_plan import MASKS, MODULES
from test_g2_layout import CFG
from test_g2_worker import WorkerFixture
from test_g5_worker import Projection, instrument


class MLP(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.gate_up_proj = Projection()
        self.down_proj = Projection()

    def forward(self, x):
        return self.down_proj(self.gate_up_proj(x))


class TestG55Ops(WorkerFixture):
    def test_requested_operators_are_scoped_to_local_rows(self):
        g5 = importlib.import_module("g5_worker")
        groups = engine("groups")
        n, suffix = 2, 2 * CFG.half
        for width in (2, 4):
            for arm, selected in MASKS.items():
                rules = {} if arm.startswith("native") else {suffix: width}
                route = groups.FixedGroups(range(4), rules, CFG.block).route(3, suffix)
                trial = dict(
                    arm=arm,
                    operators=list(selected),
                    projections=list(PADDED) if arm == "padded" else [],
                    pad_projections=arm == "padded",
                )
                spec = dict(
                    background=n,
                    g55=True,
                    linear_backend="triton",
                    pad_projections=arm == "padded",
                    g54_trial=trial,
                    g54_width=width,
                )
                parts = []
                for rank in range(route.width):
                    with self.subTest(width=width, arm=arm, rank=rank):
                        model = deepcopy(self.model)
                        instrument(model)
                        for block in model.model.layers:
                            block.mlp = MLP()
                        start = n + rank * route.shard if rank else 0
                        stop = n + (rank + 1) * route.shard
                        with ExitStack() as stack:
                            calls = stack.enter_context(
                                patch("g55_ops.make_linear", side_effect=lambda module, backend: lambda x: x)
                            )
                            for block in model.model.layers:
                                stack.enter_context(
                                    temporary_method(block.self_attn.attn, "forward", lambda q, k, v: q)
                                )
                            receipt = stack.enter_context(g5.projections(model, spec, route, rank))
                            model(self.ids[start:stop], self.positions[start:stop])
                        self.assertEqual(calls.call_count, len(selected) * CFG.layers)
                        self.assertEqual(receipt["g55"]["rows"], stop - start)
                        self.assertEqual(receipt["rows"], n + suffix if arm == "padded" else stop - start)
                        self.assertEqual(
                            receipt["g55"]["counts"], {k: CFG.layers if k in selected else 0 for k in MODULES}
                        )
                        self.assertEqual(receipt["g55"]["backend"], "triton")
                        for block in model.model.layers:
                            a = block.self_attn
                            modules = (a.qkv_proj, a.o_proj, block.mlp.gate_up_proj, block.mlp.down_proj)
                            for name, module in zip(MODULES, modules):
                                self.assertNotIn("forward", vars(module))
                                self.assertEqual(hasattr(module, "active"), name not in selected)
                        parts.append(receipt["layer_zero"])
                if arm == "native":
                    reference = parts[0]
                result = compare(reference, parts, width, n)
                self.assertTrue(all(all(row.values()) for row in result["shards"] + result["decode"]))

    def test_wrong_height_or_backend_failure_restores_model(self):
        instrument(self.model)
        for block in self.model.model.layers:
            block.mlp = MLP()
        trial = dict(arm="candidate", operators=list(MODULES), pad_projections=False)
        qkv = self.model.model.layers[0].self_attn.qkv_proj
        for size, error in ((3, ValueError), (4, RuntimeError)):
            with (
                self.assertRaises(error),
                patch("g55_ops.make_linear", side_effect=RuntimeError),
                operators(self.model, trial, "ascendc", 4),
            ):
                qkv(torch.ones(size, 4))
            self.assertNotIn("forward", vars(qkv))
        with self.assertRaises(ValueError), operators(self.model, dict(trial, pad_projections=True), "ascendc", 4):
            pass

    def test_backend_smoke(self):
        config = dict(hidden_size=8, intermediate_size=12, num_attention_heads=2, num_key_value_heads=1)
        with redirect_stdout(StringIO()):
            exercise(torch.nn.functional.linear, config, "cpu", (4, 9))
            with self.assertRaisesRegex(ValueError, "one-hot"):
                exercise(lambda x, w: torch.zeros(len(x), len(w)), config, "cpu", (4,))
