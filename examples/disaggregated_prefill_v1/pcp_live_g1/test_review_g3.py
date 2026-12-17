# SPDX-License-Identifier: Apache-2.0
"""Exercise the offline review on simulated 16-stream G3 logs and ambiguous decode assignments."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from functools import partial
from pathlib import Path
from unittest.mock import patch

import review_g3
from g1_verify import TURNS, digest
from g3_plan import trials
from g22_plan import trial_dir
from test_g2_verify import save
from test_g3_sizes import capture_arm
from test_g3_verify import _close_link, _streaming_client
from test_g22_verify import make_trial


class TestPositions(unittest.TestCase):
    def test_only_positions_consistent_with_a_full_matching(self):
        bg = [dict(chunks=[[1, 32], [3, 64]], output_ids=list(range(96)), prompt_tokens=256) for _ in range(2)]
        turns = dict(append=dict(send_ns=2), bg=bg)
        worker = dict(decode_lengths=[301, 300], decode_ids=[44, 43], top1=[45, 44, 7])
        ambiguous = review_g3._mixed(turns, worker)
        self.assertEqual(ambiguous[0], dict(before_send=32, mixed_positions=[44, 45], ambiguous=True))
        self.assertEqual(review_g3._relation(44, ambiguous[0]), "ambiguous")
        # Only stream 0 can consume the second slot, even though both match the first.
        bg[1]["output_ids"][43] += 1
        unique = review_g3._mixed(turns, worker)
        self.assertEqual([r["mixed_positions"] for r in unique], [[44], [45]])
        self.assertEqual([review_g3._relation(44, r) for r in unique], ["at", "before"])

    def test_arrival_uses_strict_per_side_send_boundary(self):
        def record(index, before):
            turns = {turn: dict(prompt_ids=[], output_ids=[]) for turn in TURNS}
            turns["bg"] = [dict(prompt_ids=[0], output_ids=[0] * 44 + [index])]
            mixed = [dict(before_send=before, mixed_positions=[45], ambiguous=False)]
            return dict(index=index, turns=turns, mixed=mixed)

        for a, b, arrival in (
            (45, 45, "both_before"),
            (45, 44, "left_before"),
            (44, 45, "right_before"),
            (44, 44, "neither_before"),
        ):
            result = review_g3._contrast([(record(1, a), record(2, b))])
            self.assertEqual(result["bg"]["0"][0]["arrival"], arrival)


class TestReviewG3(unittest.TestCase):
    @classmethod
    @patch("test_g3_sizes._http_client", _streaming_client)
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.out = Path(tmp.name)
        cls.root = cls.out / "C"
        cls.root.mkdir()
        sweep = dict(model="/m", lengths=[1024], backgrounds=[16], pairs=2)
        plan = dict(**sweep, g3=True, nonce="3" * 32, port=29587)
        cfg = dict(**sweep, seed=19884, bg_output=128, d_device=9, helper_device=10, link_port=29587)
        save(cls.out / "config.json", cfg)
        save(cls.root / "g22.json", plan)
        cls.sequence = trials(plan)
        for trial in cls.sequence:
            turns = make_trial(
                cls.root, dict(cfg, background=16), plan, trial, capture=partial(capture_arm, suffix=1024)
            )
        _close_link(cls.root, cls.sequence, turns)

    def _change(self, index, edits):
        path = trial_dir(self.root, self.sequence[index]) / "requests.jsonl"
        original = path.read_text()
        self.addCleanup(path.write_text, original)
        rows = [json.loads(line) for line in original.splitlines()]
        for stream, position in edits:
            row = rows[-1] if stream == "reuse" else rows[1 + stream]
            row["output_ids"][position] = 31001
            row["output_sha256"] = digest(row["output_ids"])
        path.write_text("".join(json.dumps(row) + "\n" for row in rows))

    def _invoke(self, *extra, code=0):
        script = Path(review_g3.__file__)
        run = subprocess.run([sys.executable, str(script), str(self.out), *extra], capture_output=True, text=True)
        self.assertEqual(run.returncode, code, run.stderr)
        self.assertEqual(run.stderr, "")
        for key in (
            str(self.out),
            "request_id",
            "g2-B1-",
            "g2-C-",
            "prompt_ids",
            "output_ids",
            "31001",
            "decode_ids",
            "top1",
            "cache_salt",
            "_ms",
        ):
            self.assertNotIn(key, run.stdout)
        return json.loads(run.stdout)

    def test_verified_pass_is_skipped_by_default(self):
        result = review_g3.review(self.out)
        self.assertEqual(result["status"], "G3_PASS")
        self.assertEqual(result["cells"], [])
        cell = self._invoke("--all-cells")["cells"][0]
        self.assertEqual(cell["measured"]["B1-C"]["differing"], 0)
        self.assertEqual(cell["measured"]["B1-C"]["comparisons"], 2)

    def test_trajectories_repeats_and_pairs(self):
        self._change(2, [(11, 44)])
        self._change(4, [(11, 49), (0, 1)])
        self._change(5, [(11, 44), ("reuse", 3)])
        result = self._invoke()
        self.assertEqual(result["status"], "G3_REVIEW")
        self.assertEqual([b["first"] for b in result["bg11_branches"]], [44, 49, 44])
        cell = result["cells"][0]
        self.assertEqual(cell["bg11"]["measured_counts"], {"B1": {"2": 2}, "C": {"1": 1, "3": 1}})
        self.assertEqual([t["trajectory"] for t in cell["bg11"]["trials"]], [1, 1, 2, 1, 3, 2])
        self.assertEqual(cell["calibration"]["B1-B1"]["differing"], 2)
        repeats = cell["measured"]["B1-B1"]
        self.assertEqual(repeats["bg"], {})
        self.assertEqual(repeats["targets"]["reuse"], [dict(field="output", first=3, trials=[[2, 5]])])
        self.assertEqual(cell["measured"]["C-C"]["bg"]["11"][0]["first"], 49)
        paired = cell["measured"]["B1-C"]
        self.assertEqual(paired["bg"]["0"][0]["arrival"], "both_before")
        self.assertEqual(
            paired["bg"]["11"],
            [dict(first=44, arrival="neither_before", vs_mixed=["after", "after"], trials=[[2, 3], [5, 4]])],
        )

    def test_incomplete_raw_files_are_rejected_without_echoing_paths(self):
        path = self.root / "release.json"
        self.addCleanup(path.write_text, path.read_text())
        path.unlink()
        self.assertIn("error", self._invoke(code=1))
