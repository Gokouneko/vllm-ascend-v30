# SPDX-License-Identifier: Apache-2.0
"""Check offline preparation without a tokenizer dependency, accelerator or model service."""

import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

import g59_inputs
import g522_preflight as preflight
from test_g59_inputs import _Characters


class TestG522(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.result = self.root / "metadata.json"
        self.config = self.root / "config.json"
        self.config.write_text(
            json.dumps(dict(model_type="glm_moe_dsa", vocab_size=151936, max_position_embeddings=32768, token="secret"))
        )
        self.argv = ["--model", str(self.root), "--name", "GLM-5.2", "--out", str(self.result)]
        tokenizer = _Characters.from_file("/local/qwen/tokenizer.json")
        tokenizer.no_padding()
        tokenizer.no_truncation()
        self.stub = patch.object(g59_inputs, "_tokenizer", return_value=tokenizer)
        self.mock = self.stub.start()
        self.addCleanup(self.stub.stop)

    def test_shard_placement_and_metadata_only(self):
        (self.root / "tokenizer.json").touch()
        flags = "--tp 4 --pp 1 --dp 2 --ep on --d-cards 8 --revision v2 --precision bf16 --kv-dtype auto --npu demo"
        with redirect_stdout(io.StringIO()):
            self.assertEqual(preflight.main(self.argv + flags.split()), 0)
        raw = self.result.read_text()
        for private in ("secret", str(self.root), "output_ids", "prompt_ids", "answers"):
            self.assertNotIn(private, raw)
        r = json.loads(raw)
        self.assertEqual(r["status"], "G522_INPUTS_CHECKED")
        self.assertFalse(r["inference_run"])
        self.assertFalse(r["pcp_validated"])
        self.assertEqual(r["required_context"], 12448)
        self.assertEqual(r["cases_checked"], 12)
        self.assertEqual(set(r["record_hits"]), {"2048", "3072", "4096"})
        for row in r["record_hits"].values():
            for turn in ("append", "reuse"):
                self.assertEqual(row["2"][turn], [2, 2])
                self.assertEqual(row["4"][turn], [1, 1, 1, 1])
        with self.assertRaises(FileExistsError):
            preflight.main(self.argv)
        self.assertEqual(self.result.read_text(), raw)

    def test_missing_tokenizer_and_unknown_deployment(self):
        args = preflight.parse(self.argv)
        r = preflight.check(args)
        self.mock.assert_not_called()
        self.assertIsNone(r["record_hits"])
        self.assertIsNone(r["declared_deployment"]["tp"])
        self.assertIn("missing_tokenizer_json", r["warnings"])
        self.assertEqual(r["status"], "G522_REVIEW")

    def test_bad_inputs_and_device_counts(self):
        (self.root / "tokenizer.json").touch()
        self.config.write_text('{"model_type":"qwen3","max_position_embeddings":4096,"vocab_size":4}')
        args = preflight.parse(self.argv + ["--tp", "8", "--pp", "1", "--dp", "2", "--d-cards", "8"])
        with redirect_stdout(io.StringIO()):
            r = preflight.check(args)
        self.assertEqual(r["cases_checked"], 0)
        for problem in (
            "check_decoder_device_count",
            "check_context_capacity",
            "model_family_unconfirmed",
            "check_tokenizer_or_record_placement",
        ):
            self.assertIn(problem, r["warnings"])

    def test_impersonation_and_private_errors(self):
        (self.root / "tokenizer.json").touch()
        self.mock.side_effect = RuntimeError("secret path")
        with redirect_stdout(io.StringIO()) as log:
            r = preflight.check(preflight.parse(self.argv))
        self.assertNotIn("secret", log.getvalue() + json.dumps(r))
        self.assertIsNone(r["record_hits"])

    def test_model_names(self):
        for model in ("DeepSeek-V4-Flash", "DeepSeek-V4.1", "GLM-5.2", "GLM-5.3"):
            self.assertEqual(preflight.parse(["--model", ".", "--name", model]).name, model)
        for args in (["--name", "DeepSeek-V3"], ["--name", "GLM-5.1"], ["--revision", "/some/path"], ["--tp", "0"]):
            with self.subTest(args=args), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                preflight.parse(self.argv + args)
