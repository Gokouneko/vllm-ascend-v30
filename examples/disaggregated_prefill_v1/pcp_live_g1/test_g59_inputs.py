# SPDX-License-Identifier: Apache-2.0
"""Exercise exact append placement and answer scoring without a model or tokenizer installation."""

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import g59_inputs


class _Characters:
    @classmethod
    def from_file(cls, path):
        if path != "/local/qwen/tokenizer.json":
            raise FileNotFoundError(path)
        return cls()

    def no_padding(self):
        self.padding = False

    def no_truncation(self):
        self.truncation = False

    def encode(self, text, *, add_special_tokens):
        if self.padding or self.truncation or add_special_tokens:
            raise ValueError("Unexpected extra tokens or truncation")
        return SimpleNamespace(ids=list(map(ord, text)))

    def decode(self, ids, *, skip_special_tokens):
        if skip_special_tokens:
            raise ValueError("Forced continuation must retain its EOS boundary")
        return "".join(map(chr, ids))


class TestG59Inputs(unittest.TestCase):
    def setUp(self):
        self.model = Path("/local/qwen")
        g59_inputs._tokenizer.cache_clear()
        self.addCleanup(g59_inputs._tokenizer.cache_clear)
        modules = patch.dict(sys.modules, {"tokenizers": SimpleNamespace(Tokenizer=_Characters)})
        modules.start()
        self.addCleanup(modules.stop)

    def test_g540_reuse_bridge_preserves_warehouse_and_question(self):
        base = dict(model=self.model, g538_sweep=True, g540_load=True)
        for seed in range(39987, 39993):
            ordinary = g59_inputs.for_run(base, seed, 2048)
            fixed = g59_inputs.for_run(dict(base, fixed_reuse=True), seed, 2048)
            tail = fixed.pop("reuse_bridge") + fixed["reuse"]
            self.assertEqual(ordinary, fixed)
            self.assertEqual(len(tail), 128)
            self.assertFalse(g59_inputs.contains_answer(self.model, tail, fixed["answers"]["reuse"]))

    def test_normalized_reply_uses_generated_digits_only(self):
        spec = dict(model=self.model, g538_sweep=True, g540_load=True, answer_reuse=True)
        task = g59_inputs.for_run(spec, 39987, 4096)
        first, second = task["answers"]["append"], task["answers"]["reuse"]

        def reply(text):
            ids = g59_inputs.reuse_reply(self.model, task, list(map(ord, text)))
            self.assertEqual(len(ids + task["reuse"]), 128)
            return "".join(map(chr, ids))

        self.assertEqual(reply(f" {first}. Other record {second}"), f" {first}.\n" + "-" * 23)
        self.assertEqual(reply(f"{first}<|im_end|>{second}"), reply(first))
        self.assertEqual(reply(f"000001 {first}"), " 000001.\n" + "-" * 23)
        for invalid in (f"<|im_end|>{first}", "no code", "12345", "1234567", "12 3456"):
            self.assertEqual(reply(invalid), "-" * 32)
        with self.assertRaises(ValueError):
            g59_inputs.for_run(dict(spec, fixed_reuse=True), 39987, 4096)

    def test_record_placement_and_turn_budgets(self):
        for suffix in (2048, 4096):
            coverage = {"append": set(), "reuse": set()}
            for seed in range(19886, 19886 + suffix // 1024):
                data = g59_inputs.build(self.model, seed, suffix)
                self.assertEqual(data, g59_inputs.build(str(self.model), seed, suffix))
                self.assertEqual([len(data[key]) for key in ("prime", "append", "reuse")], [8161, suffix - 1, 96])
                self.assertEqual(len(set(data["answers"].values())), 2)
                self.assertEqual(len(set(data["shards"].values())), 2)
                # One generated token from the prime is still inside the scheduled suffix.
                scheduled = "!" + "".join(map(chr, data["append"]))
                self.assertTrue(scheduled.startswith("!\n\n"))
                for turn, answer in data["answers"].items():
                    self.assertEqual(len(answer), 6)
                    self.assertTrue(answer.isdecimal())
                    self.assertEqual(scheduled.count(answer), 1)
                    query = "".join(map(chr, data[turn])).splitlines()[-1]
                    self.assertNotIn(answer, query)
                    record = f"\n{query} {answer}.\n"
                    position = scheduled.index(record)
                    shard = data["shards"][turn]
                    self.assertEqual(divmod(position, 1024), (shard, 512))
                    self.assertLessEqual(position + len(record), (shard + 1) * 1024)
                    coverage[turn].add(shard)
                    for key in ("prime", "reuse"):
                        self.assertNotIn(answer, "".join(map(chr, data[key])))
            for visited in coverage.values():
                self.assertEqual(visited, set(range(suffix // 1024)))

    def test_score_checks_first_number_but_leak_check_sees_all_output(self):
        for output, correct, leak in (
            (" 123456.\nNext", True, True),
            ("The code is 123456", True, True),
            ("987654 then 123456", False, True),
            ("1234567", False, True),
            ("123 456", False, False),
            ("<|im_end|>123456", False, True),
            ("No code<|endoftext|>123456", False, True),
            ("", False, False),
        ):
            with self.subTest(output=output):
                ids = list(map(ord, output))
                self.assertEqual(g59_inputs.score(self.model, ids, "123456"), correct)
                self.assertEqual(g59_inputs.contains_answer(self.model, ids, "123456"), leak)

    def test_reject_invalid_seed_length_answer_or_missing_model(self):
        for seed, suffix in ((0, 2048), (True, 2048), (1, 3072), (1, 4096.0)):
            with self.subTest(seed=seed, suffix=suffix), self.assertRaises(ValueError):
                g59_inputs.build(self.model, seed, suffix)
        with self.assertRaises(ValueError):
            g59_inputs.score(self.model, [], "")
        with self.assertRaises(FileNotFoundError):
            g59_inputs.build("/missing", 1, 2048)
