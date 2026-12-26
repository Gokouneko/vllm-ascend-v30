# SPDX-License-Identifier: Apache-2.0
"""Check local, lossless G5.18 result packaging without model or device dependencies."""

import hashlib
import json
import lzma
import random
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import g518_results


class TestResults(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(prefix="pcp results ")
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.source = self.root / "summary.json"

    def test_cli_checks_exact_files_and_includes_only_summary(self):
        (self.root / "failure.json").write_text('{"private": "local diagnostics"}')
        command = [sys.executable, "-B", g518_results.__file__, str(self.root)]
        for run, status in enumerate(("PASS", "REVIEW", "CANDIDATE", "FAIL"), 1):
            with self.subTest(status=status):
                raw = ('{ "status": "G518_' + status + '", "cases": [] }\r\n').encode()
                self.source.write_bytes(raw)
                args = command if run == 1 else [*command, "--run", str(run)]
                result = subprocess.run(args, check=True, text=True, capture_output=True)
                name = f"pcp-live-g518-run{run}-summary.json"
                archive = self.root / f"{name}.xz"
                manifest = self.root / f"{name}.sha256"
                self.assertEqual(result.stdout.splitlines(), [str(archive), str(manifest)])
                stored = archive.read_bytes()
                self.assertEqual(lzma.decompress(stored), raw)
                self.assertEqual(
                    manifest.read_text().splitlines(),
                    [
                        f"{hashlib.sha256(raw).hexdigest()}  {name}",
                        f"{hashlib.sha256(stored).hexdigest()}  {archive.name}",
                    ],
                )
                self.assertEqual(self.source.read_bytes(), raw)
                self.assertFalse((self.root / name).exists())
                self.assertEqual(g518_results.pack(self.root, run), (archive, manifest))

    def test_g520_is_explicit_and_checks_both_files(self):
        self.source.write_text('{"status":"G520_REVIEW"}')
        with self.assertRaises(ValueError):
            g518_results.pack(self.root)
        archive, manifest = g518_results.pack(self.root, stage="g520")
        self.assertEqual(archive.name, "pcp-live-g520-run1-summary.json.xz")
        self.assertEqual(lzma.decompress(archive.read_bytes()), self.source.read_bytes())
        self.assertIn(hashlib.sha256(archive.read_bytes()).hexdigest(), manifest.read_text())
        self.source.write_text('{"status":"G518_REVIEW"}')
        with self.assertRaises(ValueError):
            g518_results.pack(self.root, stage="g520")

    def test_split_and_recombine_large_summary(self):
        for stage in ("g521", "g526", "g527", "g529", "g530", "g531", "g532"):
            with self.subTest(stage=stage):
                self._check_split(stage)

    def _check_split(self, stage):
        rng = random.Random(521)
        value = dict(status=f"{stage.upper()}_REVIEW", cases=[rng.getrandbits(256) for _ in range(4200)])
        self.source.write_text(json.dumps(value))
        paths = g518_results.result_files(self.root, stage=stage)
        *parts, manifest = paths
        self.assertGreater(len(parts), 1)
        self.assertEqual(parts, sorted(parts))
        self.assertTrue(all(0 < path.stat().st_size <= 75000 for path in parts))
        joined = b"".join(path.read_bytes() for path in parts)
        self.assertEqual(lzma.decompress(joined), self.source.read_bytes())
        self.assertIn(hashlib.sha256(joined).hexdigest(), manifest.read_text())
        self.assertEqual(paths, g518_results.result_files(self.root, stage=stage))
        parts[0].write_bytes(b"changed")
        with self.assertRaises(FileExistsError):
            g518_results.result_files(self.root, stage=stage)
        self.assertEqual(parts[0].read_bytes(), b"changed")

    def test_g521_short_summary_and_stage_validation(self):
        self.source.write_text('{"status":"G521_PASS"}')
        with self.assertRaises(ValueError):
            g518_results.result_files(self.root, stage="g520")
        archive, manifest = g518_results.result_files(self.root, stage="g521")
        self.assertEqual(archive.name, "pcp-live-g521-run1-summary.json.xz")
        self.assertTrue(manifest.is_file())
        self.assertEqual(lzma.decompress(archive.read_bytes()), self.source.read_bytes())

    def test_reject_foreign_or_missing_status_and_invalid_runs(self):
        for value in ([], {}, {"status": "G517_PASS"}, {"status": "G518_OTHER"}, {"status": None}):
            with self.subTest(value=value), self.assertRaises(ValueError):
                self.source.write_text(json.dumps(value))
                g518_results.pack(self.root)
        self.source.write_text('{"status":"G518_PASS"}')
        with self.assertRaises(ValueError):
            g518_results.pack(self.root, 0)
        self.assertEqual(list(self.root.iterdir()), [self.source])

    def test_preserve_existing_results_on_conflict(self):
        self.source.write_text('{"status":"G518_REVIEW"}')
        archive, manifest = g518_results.pack(self.root)
        original = archive.read_bytes(), manifest.read_bytes()
        self.source.write_text('{"status":"G518_FAIL"}')
        with self.assertRaises(FileExistsError):
            g518_results.pack(self.root)
        self.assertEqual((archive.read_bytes(), manifest.read_bytes()), original)
        self.source.write_text('{"status":"G518_REVIEW"}')
        manifest.write_bytes(b"pre-existing")
        with self.assertRaises(FileExistsError):
            g518_results.pack(self.root)
        self.assertEqual(manifest.read_bytes(), b"pre-existing")
