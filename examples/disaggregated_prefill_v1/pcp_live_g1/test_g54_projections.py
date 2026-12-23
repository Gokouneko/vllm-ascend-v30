# SPDX-License-Identifier: Apache-2.0
"""Exercise selective padding on each rank, including the zero-offset control, with a tiny model."""

import importlib
from contextlib import ExitStack
from copy import deepcopy

from g1_split import temporary_method
from g2_bootstrap import engine
from g54_plan import MASKS, MODULES
from g54_probe import compare
from test_g2_layout import CFG
from test_g2_worker import WorkerFixture
from test_g5_worker import instrument


class TestControlledProjections(WorkerFixture):
    def test_actual_heights_offsets_and_unchanged_logical_rows(self):
        g5 = importlib.import_module("g5_worker")
        groups = engine("groups")
        n, suffix = 2, 2 * CFG.half
        for width in (2, 4):
            for arm, mask in MASKS.items():
                with self.subTest(width=width, arm=arm):
                    rules = {} if arm.startswith("native") else {suffix: width}
                    route = groups.FixedGroups(range(4), rules, CFG.block).route(3, suffix)
                    spec = dict(
                        background=n,
                        pad_projections=bool(mask),
                        g54_trial=dict(arm=arm, projections=list(mask)),
                        g54_width=width,
                    )
                    participants = []
                    for rank in range(route.width):
                        model = deepcopy(self.model)
                        modules = instrument(model)
                        start = n + rank * route.shard if rank else 0
                        stop = n + (rank + 1) * route.shard
                        with ExitStack() as stack:
                            for layer in model.model.layers:
                                stack.enter_context(
                                    temporary_method(layer.self_attn.attn, "forward", lambda q, k, v: q)
                                )
                            receipt = stack.enter_context(g5.projections(model, spec, route, rank))
                            model(self.ids[start:stop], self.positions[start:stop])
                        for i, module in enumerate(modules):
                            padded = MODULES[i % 3] in mask
                            actual = module.active
                            offset = start if padded and arm != "qkv_zero" else 0
                            self.assertEqual(len(actual), n + suffix if padded else stop - start)
                            self.assertEqual(
                                actual.nonzero().flatten().tolist(), list(range(offset, offset + stop - start))
                            )
                            self.assertNotIn("forward", vars(module))
                        self.assertEqual(receipt["counts"], {k: CFG.layers if k in mask else 0 for k in MODULES})
                        participants.append(receipt["layer_zero"])
                    if arm == "native":
                        reference = participants[0]
                    diff = compare(reference, participants, width, n)
                    self.assertTrue(all(all(row.values()) for row in diff["shards"] + diff["decode"]))
