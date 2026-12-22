# SPDX-License-Identifier: Apache-2.0
"""Run G5.2 audits against real client streams and synthetic one-host forward intervals."""

import json
import subprocess
import sys
import tempfile
import unittest
from contextlib import ExitStack
from pathlib import Path

import g52_verify
from g1_verify import digest
from g5_plan import WAKE_MATCH, trial_dir
from g52_plan import RULES, seed_for, waves
from test_g2_verify import save
from test_g5_verify import _capture, _load, _write_rows


def _wave_fixture(root, spec, number, group):
    base = (number + 1) * 1_000_000_000
    for i, trial in enumerate(group):
        owner = trial["owner"]
        folder = trial_dir(root, trial)
        rows = _capture(root, dict(spec, seed=seed_for(spec, trial)), trial)
        # Shift serial mock client runs onto a shared timeline with a 30 ms append window.
        send = rows[1]["send_ns"]

        def shift(t, send=send):
            return base + (t - send) + (30_000_000 if t > send else 0)

        for row in rows:
            for key in ("send_ns", "first_ns", "last_ns", "done_ns"):
                row[key] = shift(row[key])
            row["chunks"] = [[shift(t), n] for t, n in row["chunks"]]
        _write_rows(folder, rows)
        for name in ("warm", "worker", "entry"):
            path = folder / f"{name}.json"
            save(path, dict(_load(path), pid=50 + owner, group_id=200 + owner))
        for path in [folder / "warm.json", *folder.glob("warm-*.json"), *folder.glob("helper-*.json")]:
            save(path, dict(_load(path), prefix_sha256=rows[0]["prompt_sha256"]))
        ready = base + i * 100_000
        # All controls are non-overlapping. Only concurrent PCP calls are required to intersect.
        offset = i * (3_000_000 if trial["mode"] == "B1" else 250_000)
        start = base + 1_000_000 + offset
        save(folder / "g52-ready.json", dict(wave=number, owner=owner, index=trial["index"], ready_ns=ready))
        path = folder / "worker.json"
        save(path, dict(_load(path), g52_wave=number, g52_ready_ns=ready, mixed_start_ns=start, mixed_ms=2))


class TestG52Verify(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.root = Path(tmp.name)
        cls.spec = dict(
            experiment="G5",
            g51=False,
            g52=True,
            wake_match=WAKE_MATCH,
            seed=19886,
            background=2,
            bg_output=64,
            model="/private/model",
            nonce="mock",
            p_device=8,
            devices=list(range(8)),
            owners=list(range(8)),
            lengths=[2048, 4096],
            rules=RULES,
            link_port=29587,
            pad_projections=False,
        )
        save(cls.root / "plan.json", cls.spec)
        cls.sequence = waves(cls.spec)
        for number, group in enumerate(cls.sequence):
            _wave_fixture(cls.root, cls.spec, number, group)

    def setUp(self):
        self.restore = ExitStack()
        self.addCleanup(self.restore.close)

    def folder(self, wave, group):
        return trial_dir(self.root, self.sequence[wave][group])

    def change(self, path, **updates):
        self.restore.callback(path.write_bytes, path.read_bytes())
        save(path, dict(_load(path), **updates))

    def test_parallel_pcp_despite_nonoverlapping_controls(self):
        report = json.loads(subprocess.check_output([sys.executable, "-BS", g52_verify.__file__, self.root]))
        self.assertEqual((report["status"], report["resident_decoders"]), ("G52_PASS", 8))
        self.assertEqual((report["pcp_waves"], report["overlapping_pcp_waves"], report["pcp_trials"]), (6, 6, 16))
        control, pairs, *_, fours = report["waves"]
        self.assertEqual(control["overlap_ms"], 0)
        self.assertEqual(pairs["owners"], [0, 2, 4, 6])
        self.assertEqual(pairs["start_offsets_ms"], [0, 0.25, 0.5, 0.75])
        self.assertEqual(pairs["overlap_ms"], 1.25)
        self.assertEqual((fours["owners"], fours["overlap_ms"]), ([3, 7], 1.75))
        for private in (self.spec["model"], "prompt_ids", "output_ids", "ready_ns", "mixed_start_ns"):
            self.assertNotIn(private, json.dumps(report))

    def test_only_partial_overlap_requires_review(self):
        # Last start exactly touches the first end. The other three still overlap the last owner.
        path = self.folder(1, 3) / "worker.json"
        self.change(path, mixed_start_ns=_load(path)["mixed_start_ns"] + 1_250_000)
        report = g52_verify.verify(self.root)
        self.assertEqual((report["status"], report["overlapping_pcp_waves"]), ("G52_REVIEW", 5))
        self.assertEqual(report["waves"][1]["overlap_ms"], 0)

    def test_output_change_requires_review_despite_overlap(self):
        folder = self.folder(1, 0)
        path = folder / "requests.jsonl"
        self.restore.callback(path.write_bytes, path.read_bytes())
        rows = [json.loads(s) for s in path.read_text().splitlines()]
        row = rows[-1]
        row["output_ids"][-1] = 31888
        row["output_sha256"] = digest(row["output_ids"])
        _write_rows(folder, rows)
        report = g52_verify.verify(self.root)
        self.assertEqual((report["status"], report["overlapping_pcp_waves"]), ("G52_REVIEW", 6))
        self.assertEqual(report["pairs"][0]["mismatches"], [dict(turn="bg", index=1, field="output_ids", position=63)])
        self.assertNotIn("31888", json.dumps(report["pairs"]))

    def test_barrier_and_clock_evidence_required(self):
        folder = self.folder(1, 0)
        path = folder / "worker.json"
        ready = _load(path)["g52_ready_ns"]
        for name, change, error in (
            ("g52-ready", dict(owner=1), "barrier receipt"),
            ("worker", dict(mixed_start_ns=ready + 1), "before all owners"),
            ("worker", dict(mixed_ms=500), "request window"),
        ):
            with self.subTest(name=name, change=change), self.restore:
                self.change(folder / f"{name}.json", **change)
                with self.assertRaisesRegex(ValueError, error):
                    g52_verify.verify(self.root)

    def test_repeated_prefix_across_groups_is_rejected(self):
        prefix = _load(self.folder(0, 0) / "warm.json")["prefix_sha256"]
        self.change(self.folder(0, 1) / "warm.json", prefix_sha256=prefix)
        with self.assertRaisesRegex(ValueError, "Repeated prompt or warm prefix"):
            g52_verify.verify(self.root)

    def test_role_change_must_preserve_residency(self):
        for name in ("join-1", "helper-1"):
            self.change(self.folder(1, 0) / f"{name}.json", pid=901)
        with self.assertRaisesRegex(ValueError, "changed process or default group"):
            g52_verify.verify(self.root)
