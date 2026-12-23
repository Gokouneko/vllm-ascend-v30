# SPDX-License-Identifier: Apache-2.0
"""Test the G5.9 review with simulated mixed steps and client event timings."""

import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stderr
from pathlib import Path
from unittest.mock import patch

import g59_inputs
import g59_verify
import review_g59
from g1_verify import digest
from g5_plan import save, trial_dir, trials
from test_g5_verify import _load, _write_rows
from test_g59 import _plan, _simulate
from test_g59_inputs import _Characters


class TestReviewG59(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_verified_archive_and_private_output(self):
        root = self.root
        save(root / "plan.json", _plan(root))
        spec = _load(root / "plan.json")
        tokenizer = _Characters.from_file("/local/qwen/tokenizer.json")
        tokenizer.no_padding()
        tokenizer.no_truncation()
        with (
            patch.object(g59_inputs, "_tokenizer", return_value=tokenizer),
            patch.object(g59_inputs, "contains_answer", return_value=True),
        ):
            for trial in trials(spec):
                _simulate(root, spec, trial)
                if trial["arm"] == "triton":
                    folder = trial_dir(root, trial)
                    path = folder / "worker.json"
                    save(path, dict(_load(path), teardown_ms=999 if trial["warmup"] else 111))
                    if trial["iteration"] == 1 and trial["owner"] == 7:
                        logs = [json.loads(line) for line in (folder / "requests.jsonl").read_text().splitlines()]
                        for row in logs:
                            if row["turn"] == "bg" and row["index"] in (0, 1):
                                row["output_ids"][5 if not row["index"] else 39] += 1
                                row["output_sha256"] = digest(row["output_ids"])
                        _write_rows(folder, logs)
            save(root / "summary.json", g59_verify.verify(root))
            output = root / "result.json"
            with patch.object(sys, "argv", ["review_g59.py", str(root), "--out", str(output)]):
                review_g59.main()
        raw = output.read_text()
        report = json.loads(raw)
        self.assertTrue(report["summary_verified"])
        self.assertEqual((report["measured_trials"], len(report["cases"])), (100, 20))
        timing = report["by_length"]["4096"]["native_vs_triton"]
        self.assertEqual(timing["mixed_ms"]["median_delta"], -2)
        self.assertEqual(timing["teardown_ms"]["median_delta"], 111)
        self.assertEqual(timing["gap_minus_mixed_teardown_ms"]["n"], 0)
        self.assertEqual(timing["reuse_ttft_ms"]["n"], 10)
        first = report["cases"][0]
        self.assertEqual(
            first["reuse_exclusions"]["native_vs_triton"],
            dict(leaked_by=["native", "triton"], input_changed=False),
        )
        changes = first["background_changes"]["native_triton_vs_triton"]
        self.assertEqual([row["relation"] for row in changes], ["before", "after"])
        self.assertEqual(changes[0]["left_positions"], [32])
        for key in ("output_ids", "request_id", "sha256", "prompt_ids", str(root)):
            self.assertNotIn(key, raw)

    def test_residuals_do_not_double_count_exchange(self):
        row = dict(timing=dict(mixed_ms=60, append_ttft_ms=200, bg_append_max_gap_ms=180))
        reuse = dict(
            ok=True,
            send_ns=0,
            first_ns=2000000,
            last_ns=3000000,
            done_ns=4000000,
            n_tokens=2,
            chunks=[[2000000, 1], [3000000, 1]],
        )
        sample = review_g59._timing(row, dict(teardown_ms=110, exchange_ms=27), dict(reuse=reuse))
        self.assertEqual(sample["ttft_minus_mixed_ms"], 140)
        self.assertEqual(sample["ttft_minus_mixed_teardown_ms"], 30)
        self.assertEqual(sample["gap_minus_mixed_teardown_ms"], 10)
        self.assertEqual(sample["reuse_ttft_ms"], 2)

    def test_pair_first_and_filter_by_turn(self):
        def case(x, y, append=True, reuse=True):
            return dict(
                timing=dict(native=dict(teardown_ms=x, reuse_ttft_ms=x), triton=dict(teardown_ms=y, reuse_ttft_ms=y)),
                same_inputs=dict(native_vs_triton=dict(append=append, reuse=reuse)),
            )

        block = [case(50, 20), case(30, 80), case(2, 1, reuse=False), case(9, 10, append=False)]
        pairs = review_g59._paired(block, "native_vs_triton", "triton")
        self.assertEqual(pairs["teardown_ms"]["median_delta"], -1)
        self.assertEqual(pairs["reuse_ttft_ms"]["median_delta"], 1)

    def test_reject_stale_summary_and_existing_output(self):
        path = self.root / "summary.json"
        save(path, dict(status="old"))
        with (
            patch.object(g59_verify, "verify", return_value=dict(status="new")),
            self.assertRaisesRegex(ValueError, "summary"),
        ):
            review_g59.review(self.root)
        with (
            patch.object(sys, "argv", ["review_g59.py", str(self.root), "--out", str(path)]),
            redirect_stderr(io.StringIO()),
            self.assertRaises(SystemExit),
        ):
            review_g59.main()
        self.assertEqual(_load(path), dict(status="old"))
