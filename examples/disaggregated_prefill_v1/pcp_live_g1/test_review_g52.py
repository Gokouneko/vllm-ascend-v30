# SPDX-License-Identifier: Apache-2.0
"""Rebuild 8D and 4D evidence, including target reuse and pre-injection background differences."""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import g52_verify
import review_g52
from g1_verify import digest
from g5_plan import WAKE_MATCH, trial_dir
from g52_plan import RULES, waves
from test_g2_verify import save
from test_g5_verify import _load, _write_rows
from test_g52_verify import _wave_fixture


def _fixture(root, size):
    root.mkdir()
    spec = dict(
        experiment="G5",
        g51=False,
        g52=True,
        wake_match=WAKE_MATCH,
        seed=19886,
        background=2,
        bg_output=64,
        model="/private/model",
        nonce=root.name,
        p_device=8,
        devices=list(range(size)),
        owners=list(range(size)),
        lengths=[2048, 4096] if size == 8 else [2048],
        rules=RULES,
        link_port=29587,
        pad_projections=False,
    )
    save(root / "plan.json", spec)
    edits = {(7, 4096): ("reuse", 0, [0, 3]), (3, 4096): ("bg", 0, [19]), (1, 2048): ("bg", 1, [59, 63])}
    if size == 4:
        # A common 4D change in both arms is visible only in the cross-size controls.
        edits[2, 2048] = ("bg", 0, [51])
    for number, group in enumerate(waves(spec)):
        _wave_fixture(root, spec, number, group)
        for trial in group:
            key = trial["owner"], trial["suffix"]
            if key not in edits or (trial["mode"] != "C" and key != (2, 2048)):
                continue
            turn, stream, positions = edits[key]
            folder = trial_dir(root, trial)
            rows = [json.loads(s) for s in (folder / "requests.jsonl").read_text().splitlines()]
            row = next(r for r in rows if (r["turn"], r["index"]) == (turn, stream))
            for pos in positions:
                row["output_ids"][pos] = 31888
            row["output_sha256"] = digest(row["output_ids"])
            _write_rows(folder, reversed(rows))
            if key == (1, 2048) and size == 8:
                # The same background change recurs with and without a pairwise warm-prefix mismatch.
                for path in [*folder.glob("warm*.json"), *folder.glob("helper-*.json")]:
                    save(path, dict(_load(path), prefix_sha256="b" * 64))
    save(root / "summary.json", g52_verify.verify(root))


class TestReviewG52(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.large, cls.small = Path(tmp.name) / "eight", Path(tmp.name) / "four"
        _fixture(cls.large, 8)
        _fixture(cls.small, 4)

    def test_cli_separates_reuse_and_background_changes(self):
        raw = subprocess.check_output([sys.executable, "-BS", review_g52.__file__, self.large, self.small])
        report = json.loads(raw)
        self.assertTrue(report["summary_verified"])
        run = report["runs"]["8d"]
        self.assertEqual(run["changed_target_pairs"], dict(prime=0, append=0, reuse=1))
        self.assertEqual(run["background_first_vs_mixed"], dict(before=1, at=0, after=1, uncertain=0))
        self.assertEqual(run["prefix_changes"], 1)
        d1_prefixes = next(p["groups"] for p in report["prefix_groups"] if p["owner"] == 1)
        self.assertEqual(sorted(map(len, d1_prefixes)), [1, 5])
        large, small = (
            {(row["owner"], row["suffix"]): row for row in report["runs"][name]["pairs"]} for name in ("8d", "4d")
        )
        self.assertEqual((len(large), len(small)), (16, 4))
        d7 = large[7, 4096]
        self.assertTrue(d7["same_warm_prefix"])
        self.assertEqual(d7["reuse_hits"], [12288, 12288])
        self.assertEqual(d7["kv_checked"], [False, True])
        self.assertEqual(d7["background"], [])
        self.assertEqual(d7["targets"]["append"]["changed"], 0)
        reuse = d7["targets"]["reuse"]
        self.assertTrue(reuse["same_prompt"])
        self.assertEqual((reuse["first"], reuse["last"], reuse["changed"]), (0, 3, 2))
        (early,) = large[3, 4096]["background"]
        self.assertEqual((early["stream"], early["first"]), (0, 19))
        self.assertEqual(early["first_vs_mixed"], dict(left="before", right="before"))
        self.assertTrue(early["first_received_before_both_appends"])
        for pairs, same in ((large, False), (small, True)):
            pair = pairs[1, 2048]
            self.assertIs(pair["same_warm_prefix"], same)
            (late,) = pair["background"]
            self.assertEqual((late["stream"], late["first"], late["last"], late["changed"]), (1, 59, 63, 2))
            self.assertEqual(late["first_vs_mixed"], dict(left="after", right="after"))
            self.assertFalse(late["first_received_before_both_appends"])
        shared = {(x["owner"], x["suffix"]): x for x in report["cross_size"]}
        self.assertEqual(set(shared), set(small))
        self.assertEqual(small[2, 2048]["background"], [])
        for arm, same in (("native", True), ("split", False)):
            comparison = shared[1, 2048][arm]
            self.assertIs(comparison["same_warm_prefix"], same)
            self.assertEqual(comparison["background"], [])
            (shift,) = shared[2, 2048][arm]["background"]
            self.assertEqual((shift["stream"], shift["first"], shift["changed"]), (0, 51, 1))
        for private in (
            "31888",
            "b" * 64,
            "/private/model",
            str(self.large),
            str(self.small),
            "prompt_ids",
            "output_ids",
        ):
            self.assertNotIn(private, raw.decode())

    def test_reject_incompatible_archives(self):
        with self.assertRaises(ValueError):
            review_g52.review(self.small, self.large)
        for file, change in (("plan", dict(seed=999)), ("summary", dict(status="G52_PASS"))):
            with self.subTest(file=file):
                path = self.small / f"{file}.json"
                before = path.read_bytes()
                try:
                    save(path, dict(_load(path), **change))
                    with self.assertRaises(ValueError):
                        review_g52.review(self.large, self.small)
                finally:
                    path.write_bytes(before)
