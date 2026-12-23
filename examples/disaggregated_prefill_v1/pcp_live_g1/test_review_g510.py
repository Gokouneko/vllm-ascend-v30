# SPDX-License-Identifier: Apache-2.0
"""Check TPOT components, session boundaries and G5.10 archive replay without a device."""

import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stderr
from pathlib import Path
from unittest.mock import patch

import g59_inputs
import g510_verify
import review_g510
from g2_metrics import summarize
from g5_plan import save, trials
from test_g2_metrics import stream
from test_g5_verify import _load
from test_g59_inputs import _Characters
from test_g510 import plan, simulate


def _turns():
    return dict(
        prime=stream("prime", [5, 6]),
        append=stream("append", [120, 130]),
        reuse=dict(stream("reuse", [220, 235]), send_ns=210_000_000),
        bg=[
            stream("bg", [20, 81, 122, 127, 137], 1),
            stream("bg", [10, 90, 102, 128, 198]),
        ],
    )


class TestReviewG510(unittest.TestCase):
    def test_peak_is_per_stream_and_includes_whole_straddling_gap(self):
        turns = _turns()
        measured = summarize([turns["append"], *turns["bg"]])
        details = review_g510.decompose(turns)
        self.assertEqual(measured["bg_append_max_gap_ms"], 41)
        self.assertEqual(details["bg_peak_mean_ms"], (41 + 26) / 2)
        self.assertEqual(details["bg_peak_contribution_ms"], (41 + 26) / 8)
        total = details["bg_peak_contribution_ms"] + details["bg_other_contribution_ms"]
        self.assertEqual(total, measured["bg_tpot_mean_ms"])
        self.assertEqual(details["bg_pre_mean_ms"], (61 + 80) / 2)
        self.assertEqual(details["bg_post_mean_ms"], ((5 + 10) / 2 + 70) / 2)
        self.assertEqual(details["prime_to_last_ms"], 1)
        self.assertEqual(details["between_turns_ms"], 204)
        self.assertEqual(details["reuse_ttft_ms"], 10)
        self.assertEqual(details["reuse_after_first_ms"], 20)

    def test_missing_segments_and_chunk_coalescing(self):
        turns = _turns()
        turns["bg"][0] = stream("bg", [20, 150], 1)
        details = review_g510.decompose(turns)
        self.assertIsNone(details["bg_pre_mean_ms"])
        self.assertIsNone(details["bg_post_mean_ms"])
        self.assertEqual(details["bg_peak_contribution_ms"], (130 + 26 / 4) / 2)
        turns["bg"][0] = stream("bg", [20, 150], 1, counts=[1, 2])
        details = review_g510.decompose(turns)
        self.assertTrue(all(details[k] is None for k in review_g510.BACKGROUND))
        self.assertEqual(details["reuse_after_first_ms"], 20)

    def test_128_tokens_and_window_boundaries(self):
        turns = _turns()
        turns["bg"] = [stream("bg", [*range(26, 101), *range(120, 173)])]
        details = review_g510.decompose(turns)
        self.assertAlmostEqual(details["bg_peak_contribution_ms"], 20 / 127)
        self.assertAlmostEqual(details["bg_other_contribution_ms"], 126 / 127)
        self.assertEqual(details["bg_pre_mean_ms"], 1)
        self.assertEqual(details["bg_post_mean_ms"], 1)

    def test_pairs_restrict_reuse_and_session_to_same_reuse_inputs(self):
        timing = dict(review_g510.decompose(_turns()), session_ms=235)
        rows = [
            dict(
                timing=dict(native=timing, resident=dict(timing, session_ms=duration)),
                same_inputs=dict(native_vs_resident=dict(append=append, reuse=reuse)),
            )
            for append, reuse, duration in [(True, True, 224), (True, False, 510), (False, False, 400)]
        ]
        values = review_g510._paired(rows, "native", "resident")["timing"]
        self.assertEqual(values["bg_peak_mean_ms"]["n"], 2)
        self.assertEqual(values["between_turns_ms"]["n"], 2)
        self.assertEqual(values["session_ms"]["median_delta"], -11)
        for metric in review_g510.REUSE:
            self.assertEqual(values[metric]["n"], 1)

    def test_verify_archive_and_exclude_private_data(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            save(root / "plan.json", plan(root))
            spec = _load(root / "plan.json")
            tokenizer = _Characters.from_file("/local/qwen/tokenizer.json")
            tokenizer.no_padding()
            tokenizer.no_truncation()
            output = root / "result.json"
            with (
                patch.object(g59_inputs, "_tokenizer", return_value=tokenizer),
                patch.object(g59_inputs, "score", return_value=True),
                patch.object(sys, "argv", ["review_g510.py", str(root), "--out", str(output)]),
            ):
                for trial in trials(spec):
                    simulate(root, spec, trial)
                summary = g510_verify.verify(root)
                save(root / "summary.json", summary)
                review_g510.main()
                raw = output.read_text()
                with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                    review_g510.main()
                self.assertEqual(output.read_text(), raw)
            report = json.loads(raw)
            self.assertTrue(report["summary_verified"])
            self.assertEqual((report["measured_trials"], len(report["cases"])), (72, 24))
            for field in ("output_ids", "request_id", "prompt_ids", "sha256", "send_ns", "chunks", str(root)):
                self.assertNotIn(field, raw)
            for key, block in report["by_length"].items():
                self.assertEqual(block["cases"], 12)
                for name, pair in block["pairs"].items():
                    recorded = summary["by_length"][key]["pairs"][name]["timing"]
                    self.assertEqual(pair["timing"]["session_ms"], recorded["session_ms"])
                    self.assertEqual(pair["timing"]["bg_peak_mean_ms"]["n"], 0)
            self.assertEqual([v["cases"] for v in report["by_owner"].values()], [6] * 4)
            self.assertEqual(report["cases"][0]["order"], ["native", "inline", "resident"])

    def test_reject_stale_summary_before_replaying_traces(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            save(root / "summary.json", dict(status="stale"))
            with patch.object(g510_verify, "verify", return_value={}), self.assertRaisesRegex(ValueError, "summary"):
                review_g510.review(root)
