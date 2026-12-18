# SPDX-License-Identifier: Apache-2.0
"""Check held-out append and decode content through the streaming client and offline input audit."""

from __future__ import annotations

import json
import random
import tempfile
import unittest
from pathlib import Path

from g2_audit import compare_rows, validate_rows
from test_g3_sizes import capture_arm


def _tokens(rng, n):
    return [rng.randrange(1000, 30000) for _ in range(n)]


class TestG4CInputs(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.config = dict(seed=19884, background=2, bg_output=64, model="/m", d_device=9, helper_device=10)

    def test_held_out_streams_keep_prime_and_resume_their_own_append_sequence(self):
        suffix = 2048
        seed = self.config["seed"]
        old_path = self.root / "legacy" / "C"
        old = capture_arm(old_path, self.config, suffix)
        self.assertNotIn("g4c_stream", json.loads((old_path / "armed.json").read_text()))
        prime = old["prime"]
        initial = prime["prompt_ids"] + prime["output_ids"]
        # The last prime output is the first of the scheduled append tokens after the 8192-token hit.
        self.assertEqual(len(initial), 8193)
        legacy = random.Random(seed)
        self.assertEqual(prime["prompt_ids"], _tokens(legacy, 8161))
        self.assertEqual(old["append"]["prompt_ids"], initial + _tokens(legacy, suffix - 1))
        self.assertEqual(old["reuse"]["prompt_ids"][-96:], _tokens(legacy, 96))
        self.assertEqual(old["bg"][0]["prompt_ids"], _tokens(random.Random(f"g2-bg-{seed}"), 256))
        transcripts = [old]
        for stream in (1, 2):
            config = dict(self.config, experiment="G4C", g4c_stream=stream)
            root = self.root / str(stream)
            native = capture_arm(root / "B1", config, suffix)
            split = capture_arm(root / "C", config, suffix)
            self.assertTrue(compare_rows(native, split)["same_prompts"])
            self.assertEqual(json.loads((root / "C" / "armed.json").read_text())["g4c_stream"], stream)
            append = random.Random(f"g4c-append-{seed}-{stream}")
            bg = random.Random(f"g4c-bg-{seed}-{stream}")
            self.assertEqual(native["append"]["prompt_ids"], initial + _tokens(append, suffix - 1))
            self.assertEqual(native["reuse"]["prompt_ids"][-96:], _tokens(append, 96))
            for row in native["bg"]:
                self.assertEqual(row["prompt_ids"], _tokens(bg, 256))
            transcripts.append(native)
        for key in ("append", "bg"):
            rows = [run[key] if key == "append" else run["bg"][0] for run in transcripts]
            self.assertEqual(len({row["prompt_sha256"] for row in rows}), 3)

    def test_audit_rejects_swapped_content_and_mislabeled_rows(self):
        config = dict(self.config, experiment="G4C", g4c_stream=1)
        folder = self.root / "C"
        capture_arm(folder, config, 4096)
        rows = [json.loads(line) for line in (folder / "requests.jsonl").read_text().splitlines()]
        self.assertTrue(all(row["g4c_stream"] == 1 for row in rows))
        for bad in (True, 2, None):
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, "input stream"):
                validate_rows([dict(rows[0], g4c_stream=bad), *rows[1:]], config, "C")
        with self.assertRaisesRegex(ValueError, "input stream"):
            validate_rows(rows, self.config, "C")
        with self.assertRaisesRegex(ValueError, "prompt does not match"):
            validate_rows([dict(row, g4c_stream=2) for row in rows], dict(config, g4c_stream=2), "C")

    def test_unknown_stream_fails_before_any_request(self):
        for bad in (None, 0, True, 1.0, "1", 3):
            path = self.root / repr(bad) / "C"
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, "input stream"):
                capture_arm(path, dict(self.config, experiment="G4C", g4c_stream=bad), 3072)
            self.assertFalse((path / "requests.jsonl").exists())
