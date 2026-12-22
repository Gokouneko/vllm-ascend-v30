# SPDX-License-Identifier: Apache-2.0
"""Exercise the full G5.1 comparison using two locally generated, verifiable trial archives."""

import json
import subprocess
import sys
import tempfile
import unittest
from contextlib import ExitStack
from pathlib import Path

import g51_verify
import review_g51
from g1_verify import digest
from g5_plan import WAKE_MATCH, trial_dir, trials
from test_g2_verify import save
from test_g5_verify import _capture, _load, _write_rows


def _replace_output(folder, replacements):
    rows = [json.loads(line) for line in (folder / "requests.jsonl").read_text().splitlines()]
    stream = next(row for row in rows if row["turn"] == "bg" and row["index"] == 1)
    for index, token in replacements.items():
        stream["output_ids"][index] = token
    stream["output_sha256"] = digest(stream["output_ids"])
    _write_rows(folder, reversed(rows))


def _fixture(root, padded):
    root.mkdir()
    spec = dict(
        experiment="G5",
        g51=True,
        wake_match=WAKE_MATCH,
        seed=19885,
        background=2,
        bg_output=64,
        model="/private/model",
        nonce="pad" if padded else "default",
        p_device=8,
        devices=[0, 1, 2, 3],
        owners=[0, 1, 2, 3],
        lengths=[2048, 3072, 4096, 6144],
        rules=g51_verify.RULES,
        link_port=29587,
        pad_projections=padded,
    )
    save(root / "plan.json", spec)
    folders = {}
    for trial in trials(spec):
        _capture(root, spec, trial)
        device, length, mode = trial["owner"], trial["suffix"], trial["mode"]
        folder = folders[device, length, mode] = trial_dir(root, trial)
        # The G5 fixture emits distinct helper processes. Use their identities on each owner's turns too.
        for name in ("warm", "worker", "entry"):
            path = folder / f"{name}.json"
            save(path, dict(_load(path), pid=50 + device, group_id=200 + device))
        if not padded and length == 3072 and mode == "C":
            _replace_output(folder, {63: 31888})
    save(root / "summary.json", g51_verify.verify(root))
    return folders


class TestNativeControls(unittest.TestCase):
    def test_a_matching_stream_does_not_imply_aligned_batches(self):
        run = dict(
            owner=0,
            suffix=3072,
            padded_run=False,
            prefix="a",
            targets={"append": ("prompt", ())},
            prompts=["x", "y"],
            outputs=[(5, 6, 7), (1, 2, 3)],
            steps=[[dict(slot=0, position=1)], [dict(slot=1, position=1)]],
        )
        controls = [
            dict(run, trial=0),
            dict(run, trial=1, steps=run["steps"][::-1]),
            dict(run, trial=2, outputs=[(5, 6, 7), (8, 2, 3)]),
            dict(run, trial=3, steps=[[dict(slot=0, position=2)], run["steps"][1]]),
            dict(run, trial=4, prefix="b"),
            dict(run, trial=5, prompts=["z", "y"]),
        ]
        result = review_g51._controls(run, 0, controls)["same_suffix"]
        self.assertEqual((result["checked"], result["matches"]), (5, 5))
        self.assertEqual((result["same_position_matches"], result["same_position_and_slot_matches"]), (4, 3))
        self.assertEqual((result["aligned_matches"], result["aligned_batches"]), (1, 1))


class TestReviewG51(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.default, cls.padded = Path(tmp.name) / "default", Path(tmp.name) / "padded"
        cls.left = _fixture(cls.default, False)
        cls.right = _fixture(cls.padded, True)

    def setUp(self):
        self.restore = ExitStack()
        self.addCleanup(self.restore.close)

    def preserve(self, path):
        self.restore.callback(path.write_bytes, path.read_bytes())

    def test_cli_validates_both_archives_and_reports_all_owners(self):
        data = subprocess.check_output([sys.executable, "-BS", review_g51.__file__, self.default, self.padded])
        report = json.loads(data)
        self.assertTrue(report["summary_verified"])
        self.assertEqual((report["groups"], report["native_trials"]), (16, 32))
        self.assertEqual(report["target_changes"], [])
        self.assertEqual(report["prefix_changes"], [])
        self.assertEqual(sorted(case["owner"] for case in report["cases"]), [0, 1, 2, 3])
        for case in report["cases"]:
            self.assertEqual((case["suffix"], case["stream"]), (3072, 1))
            self.assertEqual(case["default"]["first_vs_mixed"], dict(native="after", split="after"))
            # Both worker slots have the same timestamp-independent token pair at position 32.
            self.assertFalse(case["context"]["default"]["aligned"])
            self.assertEqual(case["context"]["default"]["ambiguous_streams"], [0, 1])
            for name in ("default", "padded", "native_repeat", "pcp_repeat"):
                diff = case[name]
                expected = (63, 63, 1) if name in ("default", "pcp_repeat") else (None, None, 0)
                self.assertEqual((diff["first"], diff["last"], diff["changed"]), expected)
            for key, total in (("same_suffix", 8), ("other_suffix", 24)):
                controls = case["native_controls"][key]
                self.assertEqual((controls["checked"], controls["matches"]), (total, 0))
                self.assertEqual(controls["same_position"], total)
                self.assertEqual((controls["same_position_and_slot"], controls["aligned_batches"]), (0, 0))
        for private in ("31888", "/private/model", str(self.default), str(self.padded), "output_ids", "prompt_ids"):
            self.assertNotIn(private, data.decode())

    def test_cross_run_change_even_when_the_padded_pair_matches(self):
        # Both padded trials reproduce the unpadded split for one owner. A padded PASS alone could miss this.
        for mode in ("B1", "C"):
            folder = self.right[2, 3072, mode]
            self.preserve(folder / "requests.jsonl")
            _replace_output(folder, {63: 31888})
        # Both paths also change another length identically, at two nonadjacent positions.
        for mode in ("B1", "C"):
            folder = self.right[1, 2048, mode]
            self.preserve(folder / "requests.jsonl")
            _replace_output(folder, {58: 31777, 63: 31888})
        summary = self.padded / "summary.json"
        self.preserve(summary)
        save(summary, g51_verify.verify(self.padded))
        report = review_g51.review(self.default, self.padded)
        cases = {(c["owner"], c["suffix"]): c for c in report["cases"]}
        self.assertEqual(len(cases), 5)
        case = cases[2, 3072]
        self.assertEqual(case["native_repeat"]["changed"], 1)
        self.assertEqual(case["pcp_repeat"]["changed"], 0)
        self.assertEqual(case["default_vs_padded"]["changed"], 1)
        self.assertEqual(case["second_vs_split"]["changed"], 0)
        self.assertEqual(case["native_controls"]["same_suffix"]["matches"], 1)
        self.assertEqual(case["native_controls"]["same_suffix"]["same_position_matches"], 1)
        self.assertEqual(case["native_controls"]["same_suffix"]["aligned_matches"], 0)
        self.assertEqual(case["native_controls"]["other_suffix"]["matches"], 0)
        case = cases[1, 2048]
        self.assertEqual((case["default"]["changed"], case["padded"]["changed"]), (0, 0))
        for name in ("native_repeat", "pcp_repeat"):
            diff = case[name]
            self.assertEqual((diff["first"], diff["last"], diff["changed"]), (58, 63, 2))

    def test_incompatible_runs(self):
        with self.assertRaises(ValueError):
            review_g51.review(self.padded, self.default)
        path = self.padded / "plan.json"
        self.preserve(path)
        save(path, dict(_load(path), seed=123))
        with self.assertRaises(ValueError):
            review_g51.review(self.default, self.padded)

    def test_modified_summary(self):
        path = self.default / "summary.json"
        self.preserve(path)
        save(path, dict(_load(path), status="G51_PASS"))
        with self.assertRaises(ValueError):
            review_g51.review(self.default, self.padded)
