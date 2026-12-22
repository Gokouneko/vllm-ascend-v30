# SPDX-License-Identifier: Apache-2.0
"""Exercise aligned background rows, post-mixed tracing and isolated timing via the resident launcher."""

from __future__ import annotations

import json
import unittest
from types import SimpleNamespace as NS

import launch_g34
import torch
from g1_verify import LAYERS, digest
from g11_trace import fingerprint
from g22_plan import trial_dir
from g32_plan import FOCUS
from g34_plan import STAGES, heights
from g34_probe import Tail, local_mlp
from g34_verify import verify
from test_g2_verify import save
from test_g3_verify import FourArmFixture
from test_g22_verify import read


class TestRuntime(unittest.TestCase):
    def test_decode_only_partition_and_padding_use_the_intended_rows(self):
        x = torch.arange(24).reshape(6, 4).bfloat16()
        for shape in ((2, 4), (4, 2), (10,), (6,)):
            with self.subTest(shape=shape):
                seen = []
                result = local_mlp(lambda block: block + len(block), x, shape, seen)
                self.assertEqual(seen, list(shape))
                expected = x + shape[0]
                if len(shape) == 2:
                    expected[shape[0] :] = x[shape[0] :] + shape[1]
                self.assertTrue(torch.equal(result, expected))
        with self.assertRaises(ValueError):
            local_mlp(lambda block: block, x, (4, 3), [])

    def test_tail_follows_the_runner_across_slot_and_width_changes(self):
        class Runner:
            def prepare_inputs(self, ids):
                return NS(req_ids=ids)

        class Model:
            def forward(self, input_ids, positions):
                return torch.stack((input_ids, positions), dim=1).bfloat16()

        runner, model = Runner(), Model()
        tail = Tail(runner, model, "focus")
        for step, order in enumerate((["other", "focus"], ["focus"])):

            def call(order=order, step=step):
                runner.prepare_inputs(order)
                # One more inactive row is passed through the model in both steps.
                tokens = [7, 8][-len(order) :] + [0]
                return model.forward(torch.tensor(tokens), torch.tensor([10 + step] * len(order) + [0]))

            result = tail.follow(call, {rid: 1 for rid in reversed(order)})
            result.zero_()
        record = tail.finish()
        self.assertEqual(record["slots"], [1, 0])
        self.assertEqual(record["widths"], [2, 1])
        self.assertEqual(record["rows"], [3, 2])
        self.assertEqual(record["positions"], [10, 11])
        self.assertEqual(record["hidden"], [fingerprint(torch.tensor([8, n]).bfloat16()) for n in (10, 11)])
        self.assertNotIn("forward", vars(model))
        self.assertNotIn("prepare_inputs", vars(runner))


def _receipts(folder, t):
    worker = read(folder / "worker.json")
    phase, label, group = t["phase"], t["g34_label"], t["pair"]
    # All sixteen synthetic streams have the same adjacent token pair. Only runner IDs disambiguate them.
    order = worker["peers"][::-1] if label != "B1" else worker["peers"]
    slot = order.index(worker["peers"][FOCUS])
    path = folder / "requests.jsonl"
    requests = [json.loads(row) for row in path.read_text().splitlines()]
    row = requests[1 + FOCUS]
    if label == "S" and group == 2:
        row["output_ids"][125] = 31001
    if phase == "timing" and group == 4 and label == "D16":
        row["output_ids"][10] = 31002
    row["output_sha256"] = digest(row["output_ids"])
    path.write_text("".join(json.dumps(r) + "\n" for r in requests))

    data = dict(order=order, mlp_rows=[heights(label, 16, 2048)] * LAYERS)
    if phase == "trace":
        a, b = "a" * 64, "b" * 64
        layers = [{field: [a] * 16 for field in (*STAGES, "history", "written")} for _ in range(LAYERS)]
        if label == "D16" and group == 1:
            layers[7]["history"][slot] = b
        tail = dict(
            request=order[slot],
            widths=[16] * 95,
            rows=[16] * 95,
            slots=[slot] * 95,
            positions=list(range(288, 383)),
            ids=row["output_ids"][32:-1],
            hidden=[a] * 95,
        )
        if label == "S" and group == 2:
            tail["widths"][122 - 33 :] = [15] * 6
            tail["hidden"][123 - 33] = b
        data.update(layers=layers, hidden=[a] * 16, tail=tail)
    else:
        worker["mixed_ms"] = {"B1": 2, "M": 3, "S": 4, "D16": 1}[label] * 1e-6
        if label == "M" and group == 3:
            worker["decode_lengths"][slot] += 1
            worker["decode_ids"][slot] += 1
            worker["top1"][slot] += 1
    worker.update(g34_label=label, phase=phase, g34=data)
    save(folder / "worker.json", worker)


class TestG34(FourArmFixture):
    expected_status = "G34_REVIEW"

    def test_launcher_keeps_tail_drift_and_excludes_unmatched_timings(self):
        out, report = self.run_review(launch_g34.main, _receipts)
        self.assertEqual(report["link"]["calls"], 29 + 42 * 58)
        trace, timing = report["cells"]
        self.assertEqual((trace["runner_order_trials"], timing["runner_order_trials"]), (20, 36))
        a, b = trace["comparisons"], timing["comparisons"]
        self.assertEqual(a["D16"]["excluded"], {"different_kv": 1})
        self.assertEqual(a["S"]["same_hidden_kv"], 64)
        self.assertEqual(a["S"]["same_output_hidden_kv"], 63)
        late = a["S"]["focus"][1]
        self.assertEqual((late["first_output"], late["later"]["widths"], late["later"]["hidden"]), (125, 122, 123))
        self.assertEqual(late["later"]["at_123"], [[16, 11, 16], [15, 4, 16]])
        self.assertIsNone(late["later"]["rows"])
        self.assertEqual(b["M"]["dropped"], [dict(group=3, reason="different_position")])
        self.assertEqual(b["S"]["dropped"], [dict(group=2, reason="background_changed")])
        self.assertEqual(b["D16"]["dropped"], [dict(group=4, reason="changed_before_append")])
        self.assertEqual(b["D16"]["metrics"]["d_mixed_ms"]["wins"], 7)
        self.assertAlmostEqual(b["S"]["metrics"]["d_mixed_ms"]["delta_ms"], 2e-6)
        for needle in ("31001", "b" * 64, "g2-C-", "output_ids"):
            self.assertNotIn(needle, json.dumps(report))
        for index, field in ((0, "tail"), (20, "layers")):
            path = trial_dir(self.root, self.sequence[index]) / "worker.json"
            original = read(path)
            invalid = read(path)
            invalid["g34"][field] = {}
            save(path, invalid)
            self.assertEqual(verify(out)["status"], "G34_FAIL")
            save(path, original)
