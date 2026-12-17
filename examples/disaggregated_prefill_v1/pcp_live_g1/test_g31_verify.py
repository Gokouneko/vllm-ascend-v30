# SPDX-License-Identifier: Apache-2.0
"""CPU replay of two physical PCP layouts, including the client and resident link receipts."""

from __future__ import annotations

import json
import tempfile
import unittest
from functools import partial
from pathlib import Path
from unittest.mock import patch

import g3_verify
from g1_verify import digest
from g22_plan import trial_dir
from g31_plan import trials
from g31_verify import Audit, verify
from test_g2_verify import save
from test_g3_sizes import capture_arm
from test_g3_verify import _close_link, _streaming_client
from test_g22_verify import make_trial, read


def _layout_records(folder, trial, turns):
    layout, size = trial["layout"], trial["suffix"]
    worker = read(folder / "worker.json")
    helper = read(folder / "helper.json")
    worker["layout"] = helper["layout"] = layout
    if layout == "Z":
        ids = turns["append"]["prompt_ids"]
        middle = ids[8192 + size // 4 : 8192 + 3 * size // 4]
        worker["suffix_ids_sha256"] = helper["token_sha256"] = digest(middle)
    # Both calibration times lie outside the measured range. Synthetic nanoseconds fit within the mock TTFT.
    duration = {"C": [70, 2, 6], "Z": [80, 1, 2]}[layout][trial["pair"]]
    worker["mixed_ms"] = duration / 1e6
    save(folder / "worker.json", worker)
    save(folder / "helper.json", helper)


class TestG31Verify(unittest.TestCase):
    @classmethod
    @patch("test_g3_sizes._http_client", _streaming_client)
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.out = Path(tmp.name)
        cls.root = cls.out / "C"
        cls.root.mkdir()
        sweep = dict(model="/m", lengths=[2048, 4096], backgrounds=[1], pairs=2)
        plan = dict(**sweep, port=29587, g3=True, g31=True, nonce="3" * 32)
        cfg = dict(**sweep, seed=19884, bg_output=128, d_device=9, helper_device=10, link_port=29587)
        save(cls.out / "config.json", cfg)
        save(cls.root / "g22.json", plan)
        cls.sequence = trials(plan)
        audit = Audit(cls.out)
        for trial in cls.sequence:
            capture = partial(capture_arm, suffix=trial["suffix"])
            turns = make_trial(cls.root, dict(cfg, background=1), plan, trial, capture=capture)
            _layout_records(trial_dir(cls.root, trial), trial, turns)
            audit.add(trial)
            if trial["index"] == 5:
                cls.checkpoint = audit.report()
        _close_link(cls.root, cls.sequence, turns)
        cls.final = audit.finish()

    def test_incremental_and_offline_layout_comparison(self):
        self.assertEqual(self.checkpoint["status"], "G31_PARTIAL")
        self.assertEqual(self.checkpoint["trials_completed"], 6)
        self.assertEqual(len(self.checkpoint["cells"]), 1)
        report = verify(self.out)
        self.assertEqual(report["status"], "G31_PASS", report["errors"])
        self.assertEqual(report, self.final)
        self.assertEqual(report["contrast"], "Z-C")
        self.assertEqual(report["trials_completed"], 12)
        self.assertEqual(report["link"]["splits"], 12)
        self.assertEqual(report["link"]["calls"], 29 + 12 * 58)
        self.assertEqual([cell["suffix"] for cell in report["cells"]], [2048, 4096])
        for cell in report["cells"]:
            self.assertEqual(cell["pair_orders"], ["C_Z", "Z_C"])
            half = cell["suffix"] // 2
            self.assertEqual(cell["rows_per_layer"], {k: dict(d=half + 1, h=half) for k in ("C", "Z")})
            self.assertEqual([t["mode"] for t in cell["step_timing"]["measured"]], ["C", "Z", "Z", "C"])
            mixed = cell["summary"]["d_mixed_ms"]
            self.assertEqual(mixed["valid_pairs"], 2)
            self.assertEqual(mixed["z_wins"], 2)
            self.assertAlmostEqual(mixed["c_median_ms"], 4e-6, places=12)
            self.assertAlmostEqual(mixed["z_median_ms"], 1.5e-6, places=12)
            self.assertAlmostEqual(mixed["median_ms"], -2.5e-6, places=12)
            for order, delta in (("C_Z", -1e-6), ("Z_C", -4e-6)):
                self.assertAlmostEqual(cell["by_order"][order]["d_mixed_ms"], delta, places=12)

    def _reject(self, stage, changes):
        originals = {}
        try:
            for name, update in changes.items():
                path = self.root / f"{name}.json"
                originals[path] = read(path)
                save(path, {**originals[path], **update})
            result = verify(self.out)
            self.assertEqual(result["status"], "G31_FAIL")
            self.assertIn(stage, result["errors"])
        finally:
            for path, record in originals.items():
                save(path, record)

    def test_reject_shared_wrong_token_slice_in_both_directions(self):
        # The worker and helper can agree on a digest while both executed the wrong partition.
        for index, other in ((2, 3), (3, 2)):
            with self.subTest(index=index):
                wrong = read(self.root / f"{other:02d}/C/helper.json")["token_sha256"]
                self._reject(
                    f"trial-{index}",
                    {
                        f"{index:02d}/C/worker": dict(suffix_ids_sha256=wrong),
                        f"{index:02d}/C/helper": dict(token_sha256=wrong),
                    },
                )

    def test_reject_partition_relabelling_or_reordered_trial(self):
        self._reject("trial-0", {"00/C/worker": dict(layout="C")})
        self._reject("trial-1", {"01/C/helper": dict(layout="Z")})
        audit = Audit(self.out)
        with self.assertRaisesRegex(ValueError, "order"):
            audit.add(self.sequence[1])
        with self.assertRaisesRegex(ValueError, "order"):
            audit.add(dict(self.sequence[0], layout="C"))

    def test_g3_and_g31_plans_are_not_interchangeable(self):
        older = g3_verify.verify(self.out)
        self.assertEqual(older["status"], "G3_FAIL")
        self.assertIn("config", older["errors"])
        self._reject("config", {"g22": dict(g31=False)})
        self._reject("config", {"g22": dict(g3=False)})

    def test_background_drift_suppresses_only_the_affected_cell(self):
        path = self.root / "03/C/requests.jsonl"
        original = path.read_text()
        self.addCleanup(path.write_text, original)
        rows = [json.loads(line) for line in original.splitlines()]
        bg = next(r for r in rows if r["turn"] == "bg")
        bg["output_ids"][44] += 1
        bg["output_sha256"] = digest(bg["output_ids"])
        path.write_text("".join(json.dumps(row) + "\n" for row in rows))
        result = verify(self.out)
        self.assertEqual(result["status"], "G31_REVIEW", result["errors"])
        affected, clean = result["cells"]
        self.assertEqual(affected["status"], "REVIEW")
        self.assertEqual(affected["mismatches"][0]["trial"], 3)
        self.assertEqual(affected["mismatches"][0]["position"], 44)
        self.assertNotIn("summary", affected)
        self.assertNotIn("step_timing", affected)
        self.assertEqual(clean, self.final["cells"][1])
