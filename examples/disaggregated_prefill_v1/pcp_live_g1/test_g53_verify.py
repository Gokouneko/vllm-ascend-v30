# SPDX-License-Identifier: Apache-2.0
"""Exercise the G5.3 archive audit with real client records and mock tensor comparisons."""

import json
import sys
import tempfile
import unittest
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import g53_numeric
import g53_verify
import launch_g5
from g1_verify import LAYERS, digest
from g5_plan import save, trial_dir, trials
from test_g5_verify import _capture, _load, _write_rows
from test_launch_g1 import SHADOW


def _archive(root):
    args = ["--g53", "--model", "/private/model", "--out", str(root), "--exp-dir", str(SHADOW), "--dry-run"]
    with patch.object(sys, "path", sys.path[:]):
        save(root / "plan.json", vars(launch_g5.parse(args)))
    spec = _load(root / "plan.json")
    folders = {}
    for trial in trials(spec):
        rows = _capture(root, dict(spec, seed=trial["seed"], pad_projections=trial["pad_projections"]), trial)
        device, arm = trial["owner"], trial["arm"]
        folder = folders[trial["source"], trial["suffix"], arm] = trial_dir(root, trial)
        state = dict(pid=50 + device, group_id=200 + device)
        save(folder / "warm.json", dict(_load(folder / "warm.json"), **state))
        worker = dict(_load(folder / "worker.json"), **state, g53_arm=arm)
        if trial["source"] == 5:
            # Make stream 0 unique and let the runner move it to the last decode slot in C.
            bg = next(r for r in rows if r["turn"] == "bg" and r["index"] == 0)
            bg["output_ids"][32] = 24789
            bg["output_sha256"] = digest(bg["output_ids"])
            worker["top1"][0 if trial["mode"] == "B1" else 7] = 24789
            _write_rows(folder, rows)
        save(folder / "entry.json", worker)
        worker["g53_mixed_logits"] = [digest(["mixed", token]) for token in worker["top1"]]
        save(folder / "worker.json", worker)
        save(
            folder / "g53-reuse.json",
            dict(
                request=worker["reuse_request"],
                append_request=worker["request"],
                pages_match=True,
                k=[digest(["k", i]) for i in range(LAYERS)],
                v=[digest(["v", i]) for i in range(LAYERS)],
                logits=digest(["reuse", 0]),
            ),
        )
    return folders


def _numeric(store, left, right):
    return dict(
        changed_kv_tensors=sum(x != y for key in ("k", "v") for x, y in zip(left[key], right[key])),
        reuse_logits=dict(output_match=left["reuse_first"] == right["reuse_first"]),
    )


class TestG53Verify(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.root = Path(tmp.name)
        cls.folders = _archive(cls.root)

    def setUp(self):
        self.restore = ExitStack()
        self.addCleanup(self.restore.close)
        self.restore.enter_context(patch.object(g53_numeric, "compare", side_effect=_numeric))
        self.logits = self.restore.enter_context(
            patch.object(g53_numeric, "logits_pair", return_value=dict(output_match=True))
        )

    def preserve(self, path):
        self.restore.callback(path.write_bytes, path.read_bytes())
        return path

    def test_arm_coverage_and_runner_slots(self):
        report = g53_verify.verify(self.root)
        self.assertEqual((report["status"], report["trials"], report["pcp_trials"]), ("G53_PASS", 20, 12))
        cases = {(c["source"], c["suffix"]): c for c in report["cases"]}
        self.assertEqual(set(cases), {(7, 4096), (5, 2048), (1, 2048), (7, 2048)})
        for case in cases.values():
            self.assertEqual(set(case["comparisons"]), {"split", "split_repeat", "native_repeat", "padded"})
        self.assertEqual((cases[1, 2048]["owner"], cases[1, 2048]["seed"]), (5, 19887))
        self.assertFalse(cases[1, 2048]["comparisons"]["split"]["focus"]["comparable"])
        focus = cases[5, 2048]["comparisons"]["split"]["focus"]
        self.assertTrue(focus["comparable"])
        self.assertEqual((focus["left"][0]["slot"], focus["right"][0]["slot"]), (0, 7))
        sha = digest(["mixed", 24789])
        self.logits.assert_any_call(self.root / "g53-values", sha, sha, 32000, 24789, 24789)
        for private in ("24789", "/private/model", str(self.root), sha, "prompt_ids", "output_ids"):
            self.assertNotIn(private, json.dumps(report))

    def test_reuse_first_token_and_kv_change_stay_with_correct_arm(self):
        folder = self.folders[7, 4096, "split"]
        log = self.preserve(folder / "requests.jsonl")
        rows = [json.loads(line) for line in log.read_text().splitlines()]
        reuse = next(row for row in rows if row["turn"] == "reuse")
        reuse["output_ids"][0] = 31888
        reuse["output_sha256"] = digest(reuse["output_ids"])
        _write_rows(folder, reversed(rows))
        path = self.preserve(folder / "g53-reuse.json")
        receipt = _load(path)
        receipt["k"][1] = digest(["modified"])
        save(path, dict(receipt, logits=digest(["reuse", 31888])))
        report = g53_verify.verify(self.root)
        self.assertEqual(report["status"], "G53_REVIEW")
        case = next(c for c in report["cases"] if c["suffix"] == 4096)
        split = case["comparisons"]["split"]
        self.assertEqual(split["targets"]["append"]["changed"], 0)
        diff = split["targets"]["reuse"]
        self.assertEqual((diff["first"], diff["last"], diff["changed"]), (0, 0, 1))
        self.assertEqual(split["numeric"]["changed_kv_tensors"], 1)
        self.assertFalse(split["numeric"]["reuse_logits"]["output_match"])
        self.assertTrue(case["comparisons"]["split_repeat"]["same_outputs"])
        self.assertEqual(case["split_vs_repeat"]["targets"]["reuse"]["changed"], 1)
        self.assertNotIn("31888", json.dumps(report))

    def test_wrong_request_or_changed_history_pages_rejected(self):
        path = self.preserve(self.folders[7, 4096, "native"] / "g53-reuse.json")
        original = _load(path)
        for change in (dict(request="foreign"), dict(append_request="foreign"), dict(pages_match=False)):
            with self.subTest(change=change):
                save(path, dict(original, **change))
                with self.assertRaisesRegex(ValueError, "reuse request or history pages"):
                    g53_verify.verify(self.root)
