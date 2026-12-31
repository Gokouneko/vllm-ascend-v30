# SPDX-License-Identifier: Apache-2.0
"""Check queue handoff, matched profiles and exports without devices."""

import io
import json
import random
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import g540_night as night
from g518_results import result_files


class TestNight(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name) / "previous"
        self.graph = self.root / "graph"
        self.graph.mkdir(parents=True)
        plan = dict(
            g540_load=True,
            devices=[6, 7, 10, 11],
            p_device=14,
            owner_loads=[2, 24, 32],
            helper_loads=[0, 1, 4],
            lengths=[2048, 3072, 4096],
        )
        (self.graph / "plan.json").write_text(json.dumps(plan))
        self.args = SimpleNamespace(
            after=self.root,
            out=self.root.parent / "new",
            dry_run=False,
            batch="all",
            devices="6,7,10,11",
            p_device=14,
            port=19100,
            kv_port=37000,
            link_port=31587,
        )

    def _complete(self, *args):
        summary = dict(
            status="G540_REVIEW",
            trials=892,
            owner_loads=[2, 24, 32],
            helper_loads=[0, 1, 4],
            lengths=[2048, 3072, 4096],
            by_background={},
        )
        (self.root / "summary.json").write_text(json.dumps(summary))
        result_files(self.root, stage="g540")

    def test_wait_then_check_export_and_devices(self):
        night.check_previous(self.root, self.args.devices, 14)
        with self.assertRaises(ValueError):
            night.check_previous(self.root, "0,1,2,3", 14)
        with patch("g540_night.time.sleep", side_effect=self._complete) as sleep, redirect_stdout(io.StringIO()):
            night.wait_for_previous(self.root)
            sleep.assert_called_once_with(30)
        (self.root / "summary.json").write_text("{}")
        with self.assertRaisesRegex(ValueError, "checksums"):
            night._check_archive(self.root, False)

    def test_no_start_on_failure_or_output_reuse(self):
        (self.graph / "failure.json").write_text('{"status":"G540_FAIL"}')
        with patch("g540_night.subprocess.run") as start, redirect_stdout(io.StringIO()):
            with self.assertRaisesRegex(ValueError, "Preceding run failed"):
                night.run(self.args)
            with self.assertRaises(FileExistsError):
                night.run(self.args)
            start.assert_not_called()

    def test_review_not_inferred_from_exit_code(self):
        self.args.after = None
        with (
            patch("g540_night.subprocess.run", return_value=SimpleNamespace(returncode=1)) as start,
            redirect_stdout(io.StringIO()),
        ):
            with self.assertRaises(FileNotFoundError):
                night.run(self.args)
            start.assert_called_once()
            self.assertEqual(start.call_args.kwargs["env"]["OUT"], str(self.args.out.resolve() / "fixed"))

    def test_smoke_quality_and_archive(self):
        peak, matrix = night.MATRIX
        self.assertEqual([s.trials for s in night.BATCHES["all"]], [34, 34, 25, 595])
        self.assertEqual(
            (peak.owners, peak.helpers[-1], peak.lengths[-1]), (matrix.owners, max(matrix.helpers), max(matrix.lengths))
        )
        self.assertNotIn("--fixed-reuse", night.CONTROLS[1].command([]))
        self.assertIn("--fixed-reuse", night.CONTROLS[0].command([]))
        score = dict(append=dict(both_correct=2), reuse=dict(n=2, both_wrong=2, excluded=0))
        cell = dict(paired_scores=score, net_saved_stream_ms_per_token=dict(n=1))
        block = dict(by_helper_load={"16": dict(by_length={"4096": cell})})
        summary = dict(
            smoke=True,
            fixed_reuse=True,
            trials=25,
            status="G540_SMOKE_REVIEW",
            owner_loads=list(peak.owners),
            lengths=[4096],
            helper_loads=[16],
            by_background={str(k): block for k in peak.owners},
        )
        (self.root / "summary.json").write_text(json.dumps(summary))
        result_files(self.root, stage="g540_smoke")
        with patch("g540_stats.review", return_value="sample"), redirect_stdout(io.StringIO()):
            with self.assertRaisesRegex(ValueError, "profile"):
                night.verify(self.root, matrix, 1)
            with self.assertRaisesRegex(ValueError, "Launcher"):
                night.verify(self.root, peak, 0)
            night.verify(self.root, peak, 1)
            target = self.root.parent / "return" / "peak"
            self.assertEqual(len(list(target.iterdir())), 3)
            self.assertFalse((target / "summary.json").exists())
            with patch("g540_night._read", return_value=summary):
                score["reuse"]["n"] = 0
                with self.assertRaisesRegex(ValueError, "Incomplete peak"):
                    night.verify(self.root, peak, 1)

    def test_missing_parts(self):
        raw = dict(status="G540_REVIEW", example=random.Random(1).getrandbits(1000000).to_bytes(125000, "big").hex())
        (self.root / "summary.json").write_text(json.dumps(raw))
        files = result_files(self.root, stage="g540")
        self.assertGreater(len(files), 2)
        self.assertEqual(set(night._check_archive(self.root, False)), set(files))
        files[0].rename(self.root / "lost")
        with self.assertRaisesRegex(ValueError, "parts"):
            night._check_archive(self.root, False)

    def _boundary(self, name=None, turn=None, *, batch="boundary", **updates):
        self.args.after = None
        self.args.batch = batch
        stages = iter(night.BATCHES[batch])

        def launch(command, env, **kwargs):
            stage = next(stages)
            self.assertEqual(command[command.index("--helper-loads") + 1], night._csv(stage.helpers))
            if stage.seed_base != night.CONTROL_SEED:
                self.assertEqual(int(command[command.index("--seed") + 1]), stage.seed_base)
            else:
                self.assertNotIn("--seed", command)
            self.assertIn("--answer-reuse", command)
            self.assertNotIn("--fixed-reuse", command)
            root = Path(env["OUT"])
            root.mkdir()
            seeds = 1 if stage.smoke else 6
            scores = {turn: dict(n=2 * seeds, both_correct=2 * seeds, excluded=0) for turn in ("append", "reuse")}
            cell = dict(paired_scores=scores, net_saved_stream_ms_per_token=dict(n=seeds))
            helpers = {str(n): dict(by_length={"4096": cell}) for n in stage.helpers}
            report = dict(
                smoke=stage.smoke,
                seed_base=stage.seed_base,
                status="G540_SMOKE_REVIEW" if stage.smoke else "G540_REVIEW",
                trials=stage.trials,
                fixed_reuse=False,
                answer_reuse=True,
                owner_loads=[24],
                helper_loads=list(stage.helpers),
                lengths=[4096],
                by_background={"24": dict(by_helper_load=helpers)},
            )
            if name == stage.name:
                (scores[turn] if turn else report).update(updates)
            (root / "summary.json").write_text(json.dumps(report))
            result_files(root, stage="g540_smoke" if stage.smoke else "g540")
            return SimpleNamespace(returncode=1)

        with (
            patch("g540_night.subprocess.run", side_effect=launch),
            patch("g540_stats.review", return_value="sample"),
            patch("g540_followup.inspect", return_value=[{"seed": 39987}]),
            redirect_stdout(io.StringIO()),
        ):
            night.run(self.args)

    def test_boundary(self):
        self.assertEqual([s.trials for s in night.BATCHES["boundary"]], [9, 34, 100])
        self.assertEqual([s.helpers for s in night.BOUNDARY], [(4,), (4,), (4, 6, 8)])
        self._boundary()
        for stage in night.BOUNDARY:
            export = self.args.out / "return" / stage.name
            self.assertEqual((export / "review.txt").read_text(), "sample\n")
            self.assertEqual((export / "followup.json").exists(), stage.name != "boundary")

    def test_boundary_with_five(self):
        stages = night.BATCHES["boundary5"]
        self.assertEqual(stages[:2], night.BOUNDARY[:2])
        self.assertEqual([s.trials for s in stages], [9, 34, 133])
        self.assertEqual(stages[-1].helpers, (4, 5, 6, 8))
        self._boundary(batch="boundary5")
        self.assertTrue((self.args.out / "return" / "boundary5" / "review.txt").is_file())

    def test_confirm5_uses_distinct_inputs(self):
        stages = night.BATCHES["confirm5"]
        self.assertEqual(
            [(s.seed_base, s.trials, s.helpers) for s in stages], [(49986, 100, (4, 5, 6)), (59988, 100, (4, 5, 6))]
        )
        self._boundary(batch="confirm5")
        for stage in stages:
            self.assertTrue((self.args.out / "return" / stage.name / "followup.json").is_file())
        self.args.out = self.root.parent / "bad-seed"
        with self.assertRaisesRegex(ValueError, "profile"):
            self._boundary(stages[0].name, batch="confirm5", seed_base=night.CONTROL_SEED)

    def test_boundary_stops_after_calibration_failure(self):
        for name, turn, updates in (
            ("answer-smoke", "append", dict(both_correct=1)),
            ("answer-check", "reuse", dict(both_correct=11)),
            ("answer-check", "reuse", dict(n=11, excluded=1)),
        ):
            with self.subTest(name=name, turn=turn, updates=updates):
                self.args.out = self.root.parent / f"{name}-{len(updates)}"
                with self.assertRaisesRegex(ValueError, "calibration"):
                    self._boundary(name, turn, **updates)
                export = self.args.out / "return" / name
                self.assertTrue((export / "followup.json").is_file())
                self.assertTrue((export / "review.txt").is_file())
                self.assertFalse((self.args.out / ("answer-check" if name == "answer-smoke" else "boundary")).exists())

    def test_boundary_rejects_other_protocols(self):
        for fixed in (False, True):
            self.args.out = self.root.parent / str(fixed)
            with self.assertRaisesRegex(ValueError, "profile"):
                self._boundary("answer-smoke", fixed_reuse=fixed, answer_reuse=False)


if __name__ == "__main__":
    unittest.main()
