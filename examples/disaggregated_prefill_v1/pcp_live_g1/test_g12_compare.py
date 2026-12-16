# SPDX-License-Identifier: Apache-2.0
"""Validate projection evidence against the native and split workers' independent traces."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import g1_verify
from g11_compare import STAGES
from g12_compare import PAIRS, add_controls, baseline
from test_g1_verify import arm, write


def tensor(rows):
    return dict(shape=[rows, 2048], dtype="torch.bfloat16", contiguous=True, offset=0)


class ProjectionEvidenceTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.out = Path(tmp.name)
        shape = patch.object(g1_verify, "KV_SHAPE", (2, 2, 1, 1))
        shape.start()
        self.addCleanup(shape.stop)
        write(self.out / "config.json", dict(d_device=9, helper_device=10, seed=1, model="/local/qwen"))
        inputs = dict(D="1" * 64, H="2" * 64)
        full = dict(D="3" * 64, H="4" * 64)
        split = dict(D="5" * 64, H="6" * 64)
        for mode in ("B1", "B2", "C"):
            folder = self.out / mode
            arm(folder)
            for side in ("D", "H"):
                path = folder / ("helper.json" if mode == "C" and side == "H" else "worker.json")
                record = json.loads(path.read_text())
                rows = 2048 if mode == "C" else 4096
                record["projection"] = dict(
                    module="Linear",
                    forward="Linear.forward",
                    quant_method=None,
                    batch_invariant=None,
                    weight=tensor(2048),
                    weight_sha256="a" * 64,
                    bias_sha256=None,
                    input=tensor(rows),
                    output=tensor(rows),
                )
                trace = {k: "b" * 64 for k in STAGES if side == "H" or not k.startswith("tail_")}
                trace.update(
                    attention=inputs[side], o_input=inputs[side], o_output=(split if mode == "C" else full)[side]
                )
                record.setdefault("layer0", {})[side] = trace
                write(path, record)

        self.file = self.out / "B1" / "projection.json"
        worker = json.loads((self.file.parent / "worker.json").read_text())
        hashes = dict(native=full, A=full, A2=full, B=split, C=split, D=full)
        comparisons = {}
        for pair in PAIRS:
            left, right = pair.split("_vs_")
            delta = int(hashes[left] != hashes[right])
            comparisons[pair] = {s: dict(different_values=delta, max_abs=delta) for s in inputs}
        write(
            self.file,
            dict(
                layer=0,
                request=worker["request"],
                prompt_sha256=worker["prompt_sha256"],
                capture=worker["projection"],
                replay_inputs={
                    k: [tensor(n) for n in sizes]
                    for k, sizes in dict(A=[4096], A2=[4096], B=[2048] * 2, C=[2048] * 2, D=[4096] * 2).items()
                },
                reference=[dict(abs_position=p) for p in (8192, 8195, 10239, 10240, 12287)],
                input_sha256=inputs,
                output_sha256=hashes,
                comparisons=comparisons,
                findings=dict.fromkeys(inputs, "split_diff_padding_matches"),
                status="G12_DIFF",
            ),
        )

    def test_rejects_inconsistent_replay(self):
        original = self.file.read_text()
        for issue in ("native", "count"):
            with self.subTest(issue=issue):
                replay = json.loads(original)
                if issue == "native":
                    replay["output_sha256"]["native"]["D"] = "f" * 64
                else:
                    replay["comparisons"]["A_vs_B"]["H"]["different_values"] = 0
                write(self.file, replay)
                with self.assertRaisesRegex(ValueError, "native trace" if issue == "native" else "difference count"):
                    baseline(self.out)

    def test_split_matches_workers_and_padding_restores_native(self):
        result = baseline(self.out)
        add_controls(self.out, result)
        self.assertEqual(result["status"], "G12_DIFF")
        for side in ("D", "H"):
            check = result["controls"][side]
            self.assertTrue(check["row_count_evidence"])
            self.assertEqual({k for k, v in check["matches_real_output"].items() if v}, {"B", "C"})

    def test_confounded_controls_suppress_attribution(self):
        path = self.out / "C" / "helper.json"
        original = path.read_text()
        for cause, flag in (("weight_sha256", "same_parameters"), ("o_input", "same_input")):
            with self.subTest(cause=cause):
                helper = json.loads(original)
                field = helper["projection"] if cause == "weight_sha256" else helper["layer0"]["H"]
                field[cause] = "f" * 64
                write(path, helper)
                result = baseline(self.out)
                add_controls(self.out, result)
                self.assertEqual(result["status"], "G12_INVALID")
                self.assertFalse(result["controls"]["H"][flag])
                self.assertFalse(any(result["controls"][s]["row_count_evidence"] for s in ("D", "H")))
