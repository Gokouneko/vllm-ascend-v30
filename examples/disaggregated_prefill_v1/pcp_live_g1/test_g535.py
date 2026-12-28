# SPDX-License-Identifier: Apache-2.0
"""CPU replay of the Qwen3 MoE launch, first block, full matrix and result packaging."""

import io
import lzma
import sys
import tempfile
import unittest
from contextlib import redirect_stderr
from pathlib import Path
from unittest.mock import patch

import g5_verify
import g59_inputs
import g518_results
import g534_verify
import g535_model
import g535_verify
import launch_g5
import review_g535
from g5_plan import save, trials
from test_g5_verify import _load
from test_g59_inputs import _Characters
from test_g534_plan import FLAGS
from test_g535_receipts import simulate_moe
from test_launch_g1 import SHADOW

MOE_FLAGS = (*FLAGS, "--g535-moe")
CONFIG = dict(
    architectures=["Qwen3MoeForCausalLM"],
    model_type="qwen3_moe",
    num_hidden_layers=48,
    num_attention_heads=32,
    num_key_value_heads=4,
    hidden_size=2048,
    head_dim=128,
    num_experts=128,
    num_experts_per_tok=8,
    moe_intermediate_size=768,
    vocab_size=151936,
    torch_dtype="bfloat16",
    max_position_embeddings=40960,
)


def _parse(root, *flags):
    return launch_g5.parse(
        ["--dry-run", "--exp-dir", str(SHADOW), "--out", str(root), "--model", "/local/qwen", *flags]
    )


class TestG535(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.model = self.root / "model"
        self.model.mkdir()
        save(self.model / "config.json", CONFIG)
        save(self.model / "tokenizer.json", {})
        # Stand in for the byte-count check without allocating a 61 GB fixture.
        self.weights = self.model / "model.safetensors"
        header = b'{"test.weight":{"dtype":"BF16","data_offsets":[0,61064245248]}}'
        self.weights.write_bytes(len(header).to_bytes(8, "little") + header)
        path = patch.object(sys, "path", sys.path[:])
        path.start()
        self.addCleanup(path.stop)

    def config(self, *opts):
        original = Path.stat
        weights = self.weights.resolve()

        def stat(path, *args, **kwargs):
            result = original(path, *args, **kwargs)
            if path == weights:
                fields = list(result)
                fields[6] += 61_064_245_248
                return type(result)(fields)
            return result

        with patch.object(Path, "stat", stat):
            return _parse(self.root, *MOE_FLAGS, "--model", str(self.model), *opts)

    def test_preflight(self):
        g535_model.check_config(CONFIG)
        for changes in (
            dict(architectures=["Qwen3ForCausalLM"]),
            dict(num_key_value_heads=8),
            dict(num_attention_heads=16),
            dict(head_dim=64),
            dict(num_hidden_layers=28),
            dict(quantization_config={"quant_method": "awq"}),
            dict(torch_dtype="float8"),
            dict(num_experts=64),
            dict(num_experts_per_tok=4),
            dict(moe_intermediate_size=1024),
            dict(use_sliding_window=True),
            dict(mlp_only_layers=[2]),
        ):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                g535_model.check_config(dict(CONFIG, **changes))
        with self.assertRaisesRegex(ValueError, "Incomplete BF16"):
            g535_model.inspect_model(self.model)
        with self.weights.open("ab") as f:
            f.write(b"half")
        with self.assertRaisesRegex(ValueError, "Truncated"):
            g535_model.inspect_model(self.model)
        header = b'{"test.weight":{"dtype":"F16","data_offsets":[0,4]}}'
        self.weights.write_bytes(len(header).to_bytes(8, "little") + header + b"1234")
        with self.assertRaisesRegex(ValueError, "Expected BF16"):
            g535_model.inspect_model(self.model)
        save(self.model / "model.safetensors.index.json", dict(weight_map={"q": "missing.safetensors"}))
        with self.assertRaisesRegex(ValueError, "missing.safetensors"):
            g535_model.inspect_model(self.model)
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            _parse(self.root, *MOE_FLAGS, "--model", str(self.model))

    def test_launch_isolation(self):
        for flags in (("--g535-moe",), (*FLAGS, "--smoke"), (*MOE_FLAGS, "--gpu-memory-utilization", "1.2")):
            with self.subTest(flags=flags), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                _parse(self.root, *flags)
        old = _parse(self.root, *FLAGS)
        new = self.config("--gpu-memory-utilization", "0.91")
        self.assertEqual(len(trials(vars(old))), 185)
        for original, moe in zip(trials(vars(old)), trials(vars(new))):
            self.assertTrue(moe.pop("g535_moe"))
            self.assertEqual(original, moe)
        for name, (cmd, device, _) in launch_g5.services(new).items():
            if device is None:
                continue
            self.assertIn(name, ("prefiller", "d4", "d5", "d6", "d7"))
            self.assertNotIn("--enable-expert-parallel", cmd)
            for arg, val in (
                ("--max-model-len", "16384"),
                ("--max-num-seqs", "24"),
                ("--gpu-memory-utilization", "0.91"),
                ("--dtype", "bfloat16"),
                ("--tensor-parallel-size", "1"),
                ("--data-parallel-size", "1"),
            ):
                self.assertEqual(cmd[cmd.index(arg) + 1], val)
        dense = launch_g5.services(old)["d4"][0]
        self.assertEqual(dense[dense.index("--max-model-len") + 1], "24576")
        self.assertNotIn("--gpu-memory-utilization", dense)

    def replay(self, smoke):
        config = self.config(*(["--smoke"] if smoke else []))
        save(self.root / "plan.json", vars(config))
        spec = _load(self.root / "plan.json")
        tokenizer = _Characters.from_file("/local/qwen/tokenizer.json")
        tokenizer.no_padding()
        tokenizer.no_truncation()
        with (
            patch.object(g59_inputs, "_tokenizer", return_value=tokenizer),
            patch.object(g59_inputs, "score", return_value=True),
        ):
            for job in trials(spec):
                simulate_moe(self.root, spec, job)
            report = g5_verify.verify(self.root)
        name = "G535_SMOKE" if smoke else "G535"
        self.assertEqual(report["status"], name + "_REVIEW")
        self.assertEqual((report["trials"], report["groups_closed"]), (12 if smoke else 185, 1))
        self.assertEqual(report["checkpoint"]["prefix_bytes"], 768 << 20)
        self.assertEqual(len(report["cases"]), 1 if smoke else 24)
        for block in report["by_background"].values():
            self.assertEqual(block["timing"]["bg_tpot_mean_ms"]["n"], 1 if smoke else 6)
        save(self.root / "summary.json", report, compact=True)
        *parts, manifest = g518_results.result_files(self.root, stage=name.lower())
        self.assertTrue(manifest.name.startswith("pcp-live-" + name.lower()))
        self.assertEqual(
            lzma.decompress(b"".join(p.read_bytes() for p in parts)), (self.root / "summary.json").read_bytes()
        )
        offline = review_g535.review(report)["by_background"]
        for block in offline.values():
            self.assertEqual(block["window_pairs"], 2 if smoke else 24)
            delta = block["deltas_ms"]["C-A"]
            self.assertAlmostEqual(delta["peak_share"] + delta["other_share"], delta["tpot"])
            self.assertAlmostEqual(delta["tpot"], block["original_tpot"]["delta_ms"]["C-A"]["mean"])
            if not smoke:
                self.assertEqual({v["window_pairs"] for v in block["by_owner"].values()}, {12})
        case = report["cases"][0]
        # A changed append output changes the next turn. Keep append timing and exclude only reuse scoring.
        for repeat in (1, 2):
            pair = case["comparisons"][f"native{repeat}_vs_pcp{repeat}"]
            pair["same_inputs"]["reuse"] = pair["eligible"]["reuse"] = False
        block = review_g535.review(report)["by_background"][str(case["background"])]
        self.assertEqual(block["paired_scores"]["C-A"]["reuse"]["excluded"], 2)
        self.assertEqual(block["paired_scores"]["C-A"]["append"]["excluded"], 0)
        case["arms"]["pcp1"]["windows"] = dict(excluded="Missing single-token timing")
        block = review_g535.review(report)["by_background"][str(case["background"])]
        self.assertEqual(block["window_pairs"], 0 if smoke else 20)
        self.assertEqual(block["original_tpot"]["n"], 1 if smoke else 6)
        self.assertEqual("deltas_ms" in block, not smoke)
        with self.assertRaisesRegex(ValueError, "Incomplete trial set"):
            review_g535.review(dict(report, drain=[]))
        with self.assertRaisesRegex(ValueError, "g535_verify"):
            g534_verify.verify(self.root)
        spec["g535_checkpoint"]["num_hidden_layers"] = 28
        save(self.root / "plan.json", spec)
        with self.assertRaisesRegex(ValueError, "preflight"):
            g535_verify.verify(self.root)

    def test_smoke(self):
        self.replay(True)

    def test_full(self):
        self.replay(False)
