# SPDX-License-Identifier: Apache-2.0
"""Check the standalone G5.40 monitor against launcher receipt layouts."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import g540_status


class TestStatus(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.graph = self.root / "graph"
        self.graph.mkdir()
        self.plan = dict(g540_load=True, owner_loads=[2, 24, 32], helper_loads=[0, 1, 4], lengths=[2048, 3072, 4096])
        (self.graph / "plan.json").write_text(json.dumps(self.plan))

    def test_progress_and_failure(self):
        (self.graph / "current.json").write_text('{"index": 891}')
        self.assertIn("checked=891/892", g540_status.status(self.root)[0])
        folder = self.graph / "891-d11-u2048-C"
        folder.mkdir()
        (folder / "checked.json").touch()
        message, code = g540_status.status(self.root)
        self.assertIn("checked=892/892", message)
        self.assertIsNone(code)
        failure = dict(status="G540_FAIL", stage="matrix", current=dict(index=891, helper_load=4), error="private")
        (self.graph / "summary.json").write_text(json.dumps(failure))
        message, code = g540_status.status(self.root)
        self.assertEqual(code, 1)
        self.assertIn("per_helper=4", message)
        self.assertNotIn("private", message)

    def test_review_counts_and_single_read(self):
        def cell(n, wrong):
            return dict(paired_scores=dict(reuse=dict(n=n, excluded=2 - n, both_correct=n - wrong, both_wrong=wrong)))

        data = dict(self.plan, status="G540_SMOKE_REVIEW", trials=25, fixed_reuse=True)
        data.update(
            helper_loads=[4],
            lengths=[4096],
            by_background={
                load: dict(by_helper_load={"4": dict(by_length={"4096": cell(n, wrong)})})
                for load, n, wrong in (("2", 0, 0), ("24", 1, 1), ("32", 2, 0))
            },
        )
        path = self.root / "summary.json"
        path.write_text(json.dumps(data))
        with patch.object(g540_status, "_read", wraps=g540_status._read) as reader:
            message, code = g540_status.status(self.root)
            reader.assert_called_once_with(path)
        self.assertEqual(code, 0)
        self.assertIn("reuse=fixed", message)
        self.assertIn("n=3 excluded=3 both_correct=2 both_wrong=1", message)
        self.assertIn("no_comparable_reuse=2/4/4096", message)


if __name__ == "__main__":
    unittest.main()
