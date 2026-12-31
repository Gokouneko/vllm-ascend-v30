# SPDX-License-Identifier: Apache-2.0
"""Check queue handoff, matched profiles and exports without devices."""

import io
import json
import random
import subprocess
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

    def _boundary(self, name=None, turn=None, *, batch="boundary", oom=None, **updates):
        self.args.after = None
        self.args.batch = batch
        stages = iter(s for s in night.BATCHES[batch] if not (oom == "smoke32" and not s.smoke and s.owners == (32,)))

        def launch(command, env, **kwargs):
            stage = next(stages)
            self.assertEqual(Path(env["OUT"]).name, stage.name)
            self.assertEqual(command[command.index("--owner-loads") + 1], night._csv(stage.owners))
            self.assertEqual(command[command.index("--lengths") + 1], night._csv(stage.lengths))
            self.assertEqual("--smoke" in command, stage.smoke)
            self.assertEqual("--g540-match-3h" in command, stage.match_3h)
            self.assertEqual("--g540-reverse-arms" in command, stage.reverse_arms)
            self.assertEqual(command[command.index("--helper-loads") + 1], night._csv(stage.helpers))
            if stage.seed_base != night.CONTROL_SEED:
                self.assertEqual(int(command[command.index("--seed") + 1]), stage.seed_base)
            else:
                self.assertNotIn("--seed", command)
            self.assertIn("--answer-reuse", command)
            self.assertNotIn("--fixed-reuse", command)
            root = Path(env["OUT"])
            root.mkdir()
            if stage.name == oom:
                self._failed_owner(root, stage.smoke)
                return SimpleNamespace(returncode=1)
            seeds = 1 if stage.smoke else 6
            scores = {turn: dict(n=2 * seeds, both_correct=2 * seeds, excluded=0) for turn in ("append", "reuse")}
            cell = dict(paired_scores=scores, net_saved_stream_ms_per_token=dict(n=seeds))
            helpers = {str(n): dict(by_length={str(k): cell for k in stage.lengths}) for n in stage.helpers}
            report = dict(
                smoke=stage.smoke,
                seed_base=stage.seed_base,
                g540_match_3h=stage.match_3h,
                g540_reverse_arms=stage.reverse_arms,
                status="G540_SMOKE_REVIEW" if stage.smoke else "G540_REVIEW",
                trials=stage.trials,
                fixed_reuse=False,
                answer_reuse=True,
                owner_loads=list(stage.owners),
                helper_loads=list(stage.helpers),
                lengths=list(stage.lengths),
                by_background={str(k): dict(by_helper_load=helpers) for k in stage.owners},
            )
            if name == stage.name:
                (scores[turn] if turn else report).update(updates)
            (root / "summary.json").write_text(json.dumps(report))
            result_files(root, stage="g540_smoke" if stage.smoke else "g540")
            return SimpleNamespace(returncode=1)

        with (
            patch("g540_night.subprocess.run", side_effect=launch),
            patch("g540_night._quick_launch", side_effect=lambda cmd, env, *_: launch(cmd, env).returncode),
            patch("g540_stats.review", return_value="sample"),
            patch("g540_stats.impact", return_value="impact"),
            patch("g540_stats.helper_impact", return_value="per-device TPOT"),
            patch("g540_stats.seed_impact", return_value="per-seed TPOT"),
            patch("g540_followup.inspect", return_value=[{"seed": 39987}]),
            redirect_stdout(io.StringIO()),
        ):
            return night.run(self.args)

    def _failed_owner(self, root, smoke):
        graph = root / "graph"
        graph.mkdir()
        devices = [6, 7, 10, 11]
        plan = dict(g540_load=True, devices=devices, p_device=14, owner_loads=[32])
        pids = {"prefiller": 123, **{f"d{d}": 123 + d for d in devices}}
        (graph / "plan.json").write_text(json.dumps(plan))
        (graph / "pids.json").write_text(json.dumps(pids))
        workers = [dict(oom=d == 11, device=d) for d in devices + [14]]
        status = "G540_SMOKE_FAIL" if smoke else "G540_FAIL"
        shared = dict(status=status, error_type="RuntimeError")
        child = dict(shared, stage="startup/d11" if smoke else "matrix")
        top = dict(shared, stage="graph", completed=[], diagnostics=dict(workers=workers), memory=dict(owners=[11]))
        for path, report in ((graph, child), (root, top)):
            (path / "summary.json").write_text(json.dumps(report))
            (path / "failure.json").write_text(json.dumps(dict(report, error="private")))

    def test_unified_order_dispatch_and_quality_gate(self):
        stages = night.BATCHES["unified"]
        self.assertEqual([s.trials for s in stages], [9, 298, 298, 100, 100])
        self.assertEqual([s.owners for s in stages], [(32,), (32,), (24,), (24,), (24,)])
        self.assertEqual(stages[0].helpers, (5,))
        for stage in stages[1:3]:
            self.assertEqual((stage.lengths, stage.helpers), ((2048, 3072, 4096), (2, 4, 5)))
        self.assertEqual(stages[3:], night.BATCHES["confirm5"])
        self.assertEqual(self._boundary(batch="unified"), 0)
        exported = self.args.out / "return"
        self.assertEqual((exported / "impact.txt").read_text().count("timing seeds"), 4)
        for stage in stages:
            self.assertTrue((exported / stage.name / "followup.json").exists())
        self.args.out = self.root.parent / "blocked"
        with self.assertRaisesRegex(ValueError, "calibration"):
            self._boundary("smoke32", "reuse", batch="unified", both_correct=1)
        self.assertTrue((self.args.out / "return" / "smoke32" / "followup.json").exists())
        self.assertFalse((self.args.out / "lengths32").exists())

    def test_unified_local_oom_preserves_24_and_returns_partial(self):
        for batch, name in (("unified", "smoke32"), ("unified", "lengths32"), ("3h", "smoke32"), ("3h", "lengths32")):
            self.args.out = self.root.parent / f"{batch}-{name}"
            with patch("g540_night.os.killpg", side_effect=ProcessLookupError) as probe:
                self.assertEqual(self._boundary(batch=batch, oom=name), 2)
                self.assertEqual(probe.call_count, 5)
                self.assertTrue(all(c.args[1] == 0 for c in probe.call_args_list))
            exported = self.args.out / "return"
            self.assertNotIn("private", (exported / name / "oom.json").read_text())
            self.assertFalse((exported / "lengths32" / "review.txt").exists())
            self.assertTrue((exported / "lengths24" / "review.txt").exists())
            self.assertTrue((exported / "confirm5-59988" / "review.txt").exists())
            self.assertIn("PARTIAL", (exported / "impact.txt").read_text())

    def test_three_hour_queue_keeps_matched_sweeps_and_one_holdout(self):
        stages = night.BATCHES["3h"]
        self.assertEqual([s.trials for s in stages], [9, 199, 199, 100])
        self.assertEqual([s.owners for s in stages], [(32,), (32,), (24,), (24,)])
        self.assertEqual((stages[0].helpers, stages[0].lengths), ((4,), (4096,)))
        for stage in stages[1:3]:
            self.assertEqual((stage.lengths, stage.helpers), ((2048, 3072, 4096), (2, 4)))
        self.assertEqual(stages[-1], night.BATCHES["confirm5"][1])
        self.assertEqual(self._boundary(batch="3h"), 0)
        exported = self.args.out / "return"
        impact = (exported / "impact.txt").read_text()
        self.assertEqual(impact.count("39987..39992"), 2)
        self.assertEqual(impact.count("59989..59994"), 1)
        self.assertFalse((exported / "confirm5-49986").exists())
        for stage in stages:
            self.assertTrue((exported / stage.name / "followup.json").exists())
        for stage in stages[1:3]:
            self.assertIn("impact", (exported / stage.name / "review.txt").read_text())
        self.args.out = self.root.parent / "blocked"
        with self.assertRaisesRegex(ValueError, "calibration"):
            self._boundary("smoke32", "append", batch="3h", both_correct=1)
        self.assertFalse((self.args.out / "lengths32").exists())

    def test_quick_single_deployment_and_oom(self):
        (stage,) = night.BATCHES["quick"]
        self.assertEqual((stage.owners, stage.helpers, stage.lengths), ((32,), (5,), (4096,)))
        self.assertEqual((stage.seed_base, stage.trials), (night.CONTROL_SEED, 34))
        self.assertEqual(self._boundary(batch="quick"), 0)
        exported = self.args.out / "return"
        self.assertEqual((exported / "impact.txt").read_text().count("39987..39992"), 1)
        self.assertTrue((exported / "quick32" / "followup.json").exists())
        self.args.out = self.root.parent / "oom"
        with patch("g540_night.os.killpg", side_effect=ProcessLookupError):
            self.assertEqual(self._boundary(batch="quick", oom="quick32"), 2)
        self.assertTrue((self.args.out / "return" / "quick32" / "oom.json").exists())
        self.assertFalse((self.args.out / "return" / "impact.txt").exists())

    def test_quick_3072(self):
        (stage,) = night.BATCHES["quick3072"]
        self.assertEqual((stage.owners, stage.helpers, stage.lengths), ((32,), (4, 5), (3072,)))
        self.assertTrue(stage.match_3h)
        self.assertEqual((stage.trials, stage.seed_base), (67, night.CONTROL_SEED))
        self.args.batch = "quick3072"
        with self.assertRaisesRegex(ValueError, "cannot wait"):
            night.run(self.args)
        self.assertEqual(self._boundary(batch="quick3072"), 0)
        exported = self.args.out / "return"
        self.assertTrue((exported / "quick3072" / "followup.json").exists())
        self.assertEqual((exported / "impact.txt").read_text().count("39987..39992"), 1)
        self.args.out = self.root.parent / "wrong"
        with self.assertRaisesRegex(ValueError, "profile"):
            self._boundary("quick3072", batch="quick3072", g540_match_3h=False)

    def test_quick_8192_profiles_never_chain(self):
        for batch, load, helpers in (
            ("quick8192", 4, (1, 2)),
            ("quick8192-8", 8, (2, 3, 4)),
            ("quick8192-32", 32, (4, 5)),
        ):
            (stage,) = night.BATCHES[batch]
            self.assertEqual((stage.owners, stage.helpers, stage.lengths), ((load,), helpers, (8192,)))
            self.assertEqual(
                (stage.trials, stage.seed_base, stage.reuse), (100 if load == 8 else 67, night.CONTROL_SEED, "answer")
            )
            self.assertIn(batch, night.QUICK_MINUTES)
            self.args.out = self.root.parent / batch
            self.assertEqual(self._boundary(batch=batch), 0)
            self.assertTrue((self.args.out / "return" / stage.name / "followup.json").exists())
            review = (self.args.out / "return" / stage.name / "review.txt").read_text()
            self.assertIn("impact", review)
            self.assertEqual("per-device TPOT" in review, load == 8)
            self.assertEqual("per-seed TPOT" in review, load == 8)
            self.args.out = self.root.parent / (batch + "-oom")
            with patch("g540_night._owner_oom", side_effect=AssertionError("no fallback")):
                self.assertEqual(self._boundary(batch=batch, oom=stage.name), 2)
            exported = self.args.out / "return"
            self.assertTrue((exported / stage.name / "oom.json").exists())
            self.assertFalse((exported / "impact.txt").exists())

    def test_8192_eight_stream_budget_and_isolation(self):
        self.args.batch = "quick8192-8"
        with self.assertRaisesRegex(ValueError, "cannot wait"):
            night.run(self.args)
        self.args.after = None
        self.assertNotIn(night.QUICK_8192_8, night.BATCHES["evening"])
        with (
            patch("g540_night.time.monotonic", return_value=10),
            patch("g540_night._quick_launch", return_value=None) as launch,
            patch("g540_night.subprocess.run", side_effect=AssertionError("unexpected second launch")),
            redirect_stdout(io.StringIO()),
        ):
            self.assertEqual(night.run(self.args), 124)
        launch.assert_called_once()
        self.assertEqual(launch.call_args.args[-1], 10 + 50 * 60)
        self.assertEqual(night._read(self.args.out / "timeout.json")["stage"], self.args.batch)

    def test_quick_timeout_and_no_queue(self):
        self.args.batch = "quick"
        with self.assertRaisesRegex(ValueError, "cannot wait"):
            night.run(self.args)
        self.args.after = None
        with (
            patch("g540_night.time.monotonic", side_effect=[0, 2, 3, 2101]),
            patch("g540_night.subprocess.Popen") as start,
            patch("g540_night.verify") as verify,
            redirect_stdout(io.StringIO()),
        ):
            child = start.return_value
            child.wait.side_effect = [subprocess.TimeoutExpired("launch", 2097), -15]
            self.assertEqual(night.run(self.args), 124)
            self.assertEqual([c.kwargs["timeout"] for c in child.wait.call_args_list], [2097, 299])
            child.terminate.assert_called_once()
            child.kill.assert_not_called()
            start.assert_called_once()
            verify.assert_not_called()
        self.assertEqual(night._read(self.args.out / "timeout.json")["status"], "G540_QUICK_TIMEOUT")
        self.assertFalse((self.args.out / "return").exists())

    def test_evening_pairs_complete_deployments(self):
        stages = night.BATCHES["evening"]
        self.assertEqual([s.name for s in stages], ["smoke32", "validate32", "validate24", "reverse24", "reverse32"])
        self.assertEqual(sum(s.trials for s in stages), 805)
        self.assertEqual(stages[:3], night.BATCHES["validate"])
        with patch("g540_night.export_pair") as export:
            self.assertEqual(self._boundary(batch="evening"), 0)
        self.assertEqual(export.call_count, 2)
        for owner, call in zip((24, 32), export.call_args_list):
            first, second, target = call.args
            self.assertEqual(target, self.args.out.resolve() / "return")
            self.assertEqual(first["owner_loads"], [owner])
            self.assertFalse(first["g540_reverse_arms"])
            self.assertEqual(second, dict(first, g540_reverse_arms=True))
        self.args.out = self.root.parent / "wrong"
        with self.assertRaisesRegex(ValueError, "profile"):
            self._boundary("reverse24", batch="evening", g540_reverse_arms=False)

    def test_evening_oom_preserves_completed_rounds(self):
        for failed, count in (("smoke32", 2), ("reverse32", 3)):
            self.args.out = self.root.parent / failed
            with (
                patch("g540_night.os.killpg", side_effect=ProcessLookupError),
                patch("g540_night.export_pair") as export,
            ):
                self.assertEqual(self._boundary(batch="evening", oom=failed), 2)
            export.assert_called_once()
            self.assertEqual(export.call_args.args[0]["owner_loads"], [24])
            impact = (self.args.out / "return" / "impact.txt").read_text()
            self.assertIn(f"PARTIAL: {failed}", impact)
            self.assertEqual(impact.count("69989..69994"), count)
            self.assertIn("reverse24", impact)

    def test_validation_queue_and_oom(self):
        stages = night.BATCHES["validate"]
        self.assertEqual([s.trials for s in stages], [9, 199, 199])
        self.assertEqual([s.owners for s in stages], [(32,), (32,), (24,)])
        self.assertEqual(stages[0], night.SMOKE32)
        for s in stages[1:]:
            self.assertEqual((s.helpers, s.lengths, s.seed_base), ((2, 4, 5), (3072, 4096), 69988))
        self.assertEqual(self._boundary(batch="validate"), 0)
        exported = self.args.out / "return"
        self.assertEqual((exported / "impact.txt").read_text().count("69989..69994"), 2)
        for stage in stages:
            self.assertTrue((exported / stage.name / "followup.json").exists())
        self.args.out = self.root.parent / "partial"
        with patch("g540_night.os.killpg", side_effect=ProcessLookupError):
            self.assertEqual(self._boundary(batch="validate", oom="smoke32"), 2)
        self.assertFalse((self.args.out / "validate32").exists())
        self.assertTrue((self.args.out / "return" / "validate24" / "review.txt").exists())

    def test_oom_rejects_unrelated_failures_and_live_processes(self):
        root = self.args.out
        root.mkdir()
        self._failed_owner(root, True)
        summary = root / "summary.json"
        original = summary.read_text()
        with patch("g540_night.os.killpg") as probe:
            for change in (dict(hccl_oom=True), dict(device=6), dict(oom=False)):
                top = json.loads(original)
                top["diagnostics"]["workers"][3].update(change)
                summary.write_text(json.dumps(top))
                self.assertFalse(night._owner_oom(root, night.SMOKE32, self.args, 1))
            summary.write_text(original)
            self.assertFalse(night._owner_oom(root, night.SMOKE32, self.args, -2))
            self.assertFalse(night._owner_oom(root, night.SWEEPS[1], self.args, 1))
            probe.assert_not_called()
            with self.assertRaisesRegex(RuntimeError, "still present"):
                night._owner_oom(root, night.SMOKE32, self.args, 1)
            self.assertFalse((root.parent / "return").exists())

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
