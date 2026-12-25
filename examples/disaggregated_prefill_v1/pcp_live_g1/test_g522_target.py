# SPDX-License-Identifier: Apache-2.0
"""Check local G5.22 checkpoint inventory and the boundary of the shareable report."""

import hashlib
import json
import tempfile
import unittest
from importlib import metadata
from pathlib import Path
from unittest.mock import patch

import g522_target


class TestTarget(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(prefix="private-checkpoint-")
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.path = self.root / "config.json"
        versions = patch.object(metadata, "version", return_value="0.34.0rc1+private-host")
        self.version = versions.start()
        self.addCleanup(versions.stop)

    def inspect(self, cfg):
        self.path.write_text(json.dumps(cfg))
        return g522_target.inspect_model(self.root)

    def test_separate_text_geometry_and_checkpoint_fingerprint(self):
        (self.root / "tokenizer.json").write_bytes(b"invalid tokenizer is not loaded")
        text = dict(
            model_type="deepseek_v41_text",
            hidden_size=4096,
            max_position_embeddings=262144,
            vocab_size=129280,
            num_hidden_layers=4,
            compress_ratios=[0, 2, 1, 0],
            n_routed_experts=256,
            sliding_window=128,
            index_head_dim=128,
            dtype="bfloat16",
        )
        quant = dict(quant_method="fp8", fmt="e4m3", weight_block_size=[128, 128])
        result = self.inspect(
            dict(architectures=["DeepseekV41ForCausalLM"], text_config=text, quantization_config=quant)
        )
        self.assertEqual(result["config_sha256"], hashlib.sha256(self.path.read_bytes()).hexdigest())
        self.assertEqual(result["config"]["architectures"], ["DeepseekV41ForCausalLM"])
        self.assertIsNone(result["config"]["vocab_size"])
        for key in text:
            self.assertEqual(result["text_config"][key], text[key])
        for key in quant:
            self.assertEqual(result["quantization"][key], quant[key])
        self.assertTrue(result["tokenizer_files"]["tokenizer.json"])
        self.assertFalse(result["tokenizer_files"]["tokenizer.model"])
        self.assertEqual(result["versions"]["vllm-ascend"], "0.34.0rc1")

    def test_glm_shared_indexer_and_missing_packages(self):
        self.version.side_effect = metadata.PackageNotFoundError()
        (self.root / "quant_model_description.json").touch()
        result = self.inspect(
            dict(
                model_type="glm_moe_dsa",
                architectures=["GlmMoeDsaForCausalLM"],
                indexer_types=["full", "shared"],
                kv_lora_rank=512,
                quantization_config=dict(quant_method="ascend", model_quant_type="W4A8C8"),
            )
        )
        self.assertEqual(result["config"]["indexer_types"], ["full", "shared"])
        self.assertEqual(result["config"]["kv_lora_rank"], 512)
        self.assertIsNone(result["text_config"]["kv_lora_rank"])
        self.assertTrue(result["quantization"]["modelslim_file"])
        self.assertEqual(result["quantization"]["model_quant_type"], "W4A8C8")
        self.assertIsNone(result["versions"]["torch-npu"])
        self.assertNotIn("supported", result)

    def test_unknown_strings_and_private_metadata_are_never_published(self):
        private = str(self.root)
        result = self.inspect(
            dict(
                _name_or_path=private,
                auto_map={"AutoModel": "private.Model"},
                text_config={"email": "private@host", "architectures": [private]},
                model_type=private,
                quantization_config={"quant_method": "private", "private": True},
            )
        )
        self.assertNotIn("private", json.dumps(result))
        self.assertIsNone(result["config"]["model_type"])
        self.assertIsNone(result["quantization"]["quant_method"])

    def test_bad_types_are_rejected(self):
        for data in (
            None,
            [],
            {"text_config": []},
            {"hidden_size": True},
            {"num_hidden_layers": -1},
            {"architectures": "GlmMoeDsaForCausalLM"},
            {"compress_ratios": [1, "bad"]},
            {"indexer_types": [False]},
            {"text_config": {"vocab_size": 2.0}},
            {"quantization_config": {"quant_method": {"bad": 1}}},
            {"quantization_config": "ascend"},
        ):
            with self.subTest(data=data), self.assertRaises(ValueError):
                self.inspect(data)

    def test_missing_corrupt_and_oversize_inputs_hide_paths(self):
        for value in (None, b"\xff", b"{", b"{}" + b" " * g522_target._LIMIT):
            if value is not None:
                self.path.write_bytes(value)
            with self.assertRaises(ValueError) as caught:
                g522_target.inspect_model(self.root)
            self.assertNotIn(str(self.root), str(caught.exception))
