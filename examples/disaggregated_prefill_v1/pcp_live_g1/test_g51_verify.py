# SPDX-License-Identifier: Apache-2.0
"""G5.1 offline checks using deterministic client streams and synthetic per-device receipts."""

import json
import subprocess
import sys
import tempfile
import unittest
from contextlib import ExitStack
from pathlib import Path

import g51_verify
from g1_verify import digest
from g5_plan import WAKE_MATCH, trial_dir, trials
from test_g2_verify import save
from test_g5_verify import _capture, _load, _write_rows


class TestG51Verify(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.root = Path(tmp.name)
        cls.spec = dict(
            experiment="G5",
            g51=True,
            wake_match=WAKE_MATCH,
            seed=19885,
            background=2,
            bg_output=64,
            model="/private/model",
            nonce="test",
            p_device=8,
            devices=[7, 3, 6, 2],
            owners=[7, 3, 6, 2],
            lengths=[2048, 3072, 4096, 6144],
            rules=g51_verify.RULES,
            link_port=29587,
            pad_projections=False,
        )
        save(cls.root / "plan.json", cls.spec)
        cls.folders = {}
        for t in trials(cls.spec):
            _capture(cls.root, cls.spec, t)
            folder = trial_dir(cls.root, t)
            cls.folders[t["owner"], t["suffix"], t["mode"]] = folder
            # The G5 fixture has one dummy owner. Keep its identity stable across roles for this matrix.
            device = t["owner"]
            for name in ("warm", "worker", "entry"):
                path = folder / f"{name}.json"
                save(path, dict(_load(path), pid=50 + device, group_id=200 + device))

    def setUp(self):
        self.restore = ExitStack()
        self.addCleanup(self.restore.close)

    def mutate(self, path, **change):
        self.restore.callback(path.write_bytes, path.read_bytes())
        save(path, dict(_load(path), **change))

    def test_check_plan(self):
        g51_verify.check_plan(dict(self.spec, seed=77, background=16, pad_projections=True))
        for overrides in (
            dict(experiment="G51"),
            dict(g51=False),
            dict(owners=[7, 3]),
            dict(owners=[7, 3, 2, 6]),
            dict(devices=[1, 2, 1, 4], owners=[1, 2, 1, 4]),
            dict(rules="2048:2,3072:2,4096:4,6144:4"),
            dict(lengths=[2048, 4096]),
            dict(wake_match=None),
            dict(seed=0),
            dict(background=0),
        ):
            with self.subTest(overrides=overrides), self.assertRaises(ValueError):
                g51_verify.check_plan(dict(self.spec, **overrides))

    def test_complete_offline_matrix(self):
        report = json.loads(subprocess.check_output([sys.executable, "-BS", g51_verify.__file__, self.root]))
        self.assertEqual(report["status"], "G51_PASS")
        self.assertEqual((report["seed"], report["reference_owner"], report["resident_decoders"]), (19885, 7, 4))
        self.assertEqual([len(report[k]) for k in ("trials", "pairs", "cross_owner")], [32, 16, 24])
        self.assertEqual([r["shard"] for r in report["coverage"]], [1024, 768, 1024, 1536])
        self.assertEqual([r["owner_rows"] for r in report["coverage"]], [1026, 770, 1026, 1538])
        self.assertTrue(all(r["owners"] == self.spec["devices"] for r in report["coverage"]))
        self.assertTrue(all(r["owner"] != 7 for r in report["cross_owner"]))
        self.assertNotIn(self.spec["model"], json.dumps(report))

    def test_matching_native_and_split_can_both_differ_from_first_device(self):
        for mode in ("B1", "C"):
            folder = self.folders[3, 3072, mode]
            path = folder / "requests.jsonl"
            self.restore.callback(path.write_bytes, path.read_bytes())
            rows = [json.loads(line) for line in path.read_text().splitlines()]
            for row in rows:
                if row["turn"] == "reuse" or (row["turn"] == "bg" and row["index"] == 1):
                    row["output_ids"][-1] = 31888
                    row["output_sha256"] = digest(row["output_ids"])
            _write_rows(folder, reversed(rows))
        report = g51_verify.verify(self.root)
        self.assertEqual(report["status"], "G51_REVIEW")
        self.assertTrue(all(p["same_outputs"] for p in report["pairs"]))
        diffs = [r for r in report["cross_owner"] if r["target_mismatches"] or r["background_mismatches"]]
        self.assertEqual([(r["owner"], r["suffix"], r["mode"]) for r in diffs], [(3, 3072, "B1"), (3, 3072, "C")])
        for item in diffs:
            self.assertEqual(item["target_mismatches"], [dict(turn="reuse", index=0, field="output_ids", position=31)])
            self.assertEqual(item["background_mismatches"], [dict(turn="bg", index=1, field="output_ids", position=63)])
        self.assertNotIn("31888", json.dumps(report))

    def test_prefix_mismatch_and_local_review(self):
        self.mutate(self.folders[6, 2048, "B1"] / "warm.json", prefix_sha256="c" * 64)
        report = g51_verify.verify(self.root)
        self.assertEqual(report["status"], "G51_REVIEW")
        self.assertEqual(
            [(r["owner"], r["suffix"], r["mode"]) for r in report["cross_owner"] if not r["same_warm_prefix"]],
            [(6, 2048, "B1")],
        )

    def test_local_review_survives_matching_cross_owner_checks(self):
        for device in self.spec["devices"]:
            self.mutate(self.folders[device, 2048, "B1"] / "warm.json", prefix_sha256="c" * 64)
        cli = Path(g51_verify.__file__).with_name("g5_verify.py")
        proc = subprocess.run([sys.executable, "-BS", cli, self.root], capture_output=True, check=False)
        self.assertEqual(proc.returncode, 1, proc.stderr)
        report = json.loads(proc.stdout)
        self.assertEqual(report["status"], "G51_REVIEW")
        self.assertTrue(all(r["same_warm_prefix"] for r in report["cross_owner"]))
        self.assertEqual([r["owner"] for r in report["pairs"] if not r["same_warm_prefix"]], self.spec["devices"])

    def test_helper_changed_default_group(self):
        folder = self.folders[7, 3072, "C"]
        # G5 per-trial validation sees matching join and completion, but other trials use another group ID.
        for name in ("join-3", "helper-3"):
            self.mutate(folder / f"{name}.json", group_id=999)
        with self.assertRaisesRegex(ValueError, "D3 changed process"):
            g51_verify.verify(self.root)

    def test_owner_restarted_after_helping(self):
        for name in ("warm", "worker"):
            self.mutate(self.folders[3, 2048, "B1"] / f"{name}.json", pid=99)
        with self.assertRaisesRegex(ValueError, "D3 changed process"):
            g51_verify.verify(self.root)

    def test_corrupt_shard_receipt_still_fails_g5(self):
        self.mutate(self.folders[7, 3072, "C"] / "helper-3.json", counts=[1024] * 28)
        with self.assertRaisesRegex(ValueError, "physical query count"):
            g51_verify.verify(self.root)
