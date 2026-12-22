# SPDX-License-Identifier: Apache-2.0
"""Check G4I against simulated native repeats and a complete G4H run with one late divergence."""

import json
from functools import partial
from unittest.mock import patch

import g4i_compare
import g4i_verify
import launch_g4h
import launch_g4i
from g1_verify import digest
from g22_plan import trial_dir
from test_g2_verify import save
from test_g3_sizes import _http_client
from test_g4 import _capture
from test_g4h import G4HFixture
from test_g22_verify import read


def _repeat(t, mode, folder, config):
    followup = config["experiment"] == "G4I"
    with patch("test_g3_sizes._http_client", partial(_http_client, ready=33 if followup else 32)):
        turns = _capture(t, mode, folder, config)
    if followup:
        for bg in turns["bg"]:
            bg["chunks"][32][0] = turns["append"]["send_ns"] - 1000
    if not followup and t["index"] != 195:
        return turns
    # Preserve the true position even if only 33 tokens have reached the client.
    worker = read(folder / "worker.json")
    pos = 35 if followup and t["pair"] == 2 else 34
    n = t["background"]
    worker.update(decode_lengths=[256 + pos] * n, decode_ids=[pos - 1] * n, top1=[pos] * n + [0])
    worker["peers"][1], worker["peers"][2] = worker["peers"][2], worker["peers"][1]
    save(folder / "worker.json", worker)
    if not followup or (t["pair"] in (1, 2) and t["g4f_arm"] == "R"):
        row = turns["bg"][2]
        row["output_ids"][69] = 12345
        row["output_sha256"] = digest(row["output_ids"])
    return turns


class TestG4I(G4HFixture):
    capture = staticmethod(_repeat)
    expected_status = "G4I_REVIEW"

    def test_one_shape_native_recurrence_and_strict_position_coverage(self):
        out, report = self.run_review(launch_g4i.main, None)
        self.assertEqual(report["trials_completed"], 39)
        record = read(out / "summary.json")
        self.assertEqual(record["link"], dict(calls=783, prefix_transfers=1, splits=13))
        cell = record["cells"][0]
        self.assertEqual(cell["rows"][0]["arms"]["E"]["before"], 33)
        self.assertEqual(cell["coverage"]["B1"]["at_34"], 11)
        self.assertNotIn(2, cell["all_at_34"])
        self.assertEqual(cell["rows"][0]["comparisons"]["R_vs_E"]["first_output"], 69)
        self.assertEqual(g4i_compare.compare(out, out)["failed_stage"], "g4h")
        original_worker = trial_dir(out / "C", self.sequence[0]) / "worker.json"
        self.expected_status = "G4H_REVIEW"
        source, _ = self.run_review(launch_g4h.main, None)
        review = g4i_compare.compare(out, source)
        self.assertTrue(review["summaries_verified"], review)
        self.assertEqual(review["counts"]["R"]["full_matches"], 2)
        self.assertEqual(review["counts"]["R"]["matches_at_34_slot_1"], 1)
        self.assertEqual(review["counts"]["R"]["matches_same_batch"], 1)
        self.assertEqual(review["counts"]["E"]["full_matches"], 0)
        self.assertNotIn("12345", json.dumps(review))
        self.assertNotIn("prompt_sha256", json.dumps(review))
        corrupted = read(original_worker)
        corrupted["decision"]["reason"] = "candidate"
        save(original_worker, corrupted)
        self.assertEqual(g4i_verify.verify(out)["status"], "G4I_FAIL")
