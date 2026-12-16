# SPDX-License-Identifier: Apache-2.0
"""Check replay verdicts against native and split worker evidence on CPU."""

import json
import struct
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import g1_verify
from g11_compare import STAGES, add_controls
from test_g1_verify import arm, write


class ReplayControlsTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.out = Path(tmp.name)
        shape = patch.object(g1_verify, "KV_SHAPE", (2, 2, 1, 1))
        shape.start()
        self.addCleanup(shape.stop)
        config = dict(d_device=9, helper_device=10, seed=1, model="/local/qwen")
        write(self.out / "config.json", config)
        for mode in ("B1", "B2", "C"):
            folder = self.out / mode
            arm(folder)
            for side in ("D", "H"):
                path = folder / ("helper.json" if mode == "C" and side == "H" else "worker.json")
                record = json.loads(path.read_text())
                fields = [k for k in STAGES if side == "H" or not k.startswith("tail_")]
                record.setdefault("layer0", {})[side] = dict.fromkeys(fields, "a" * 64)
                write(path, record)
        _, b1 = g1_verify.validate_arm(self.out / "B1", config)
        replay = {"capture": {"c2_sha256": {"D": "a" * 64, "H": "c" * 64}}}
        self.report = dict(status="G11_DIFF", B1=b1, replay=replay)

    def test_history_mismatch_fails_even_with_matching_kv_dumps(self):
        path = self.out / "C" / "helper.json"
        data = json.loads(path.read_text())
        data["layer0"]["H"]["history_value"] = "b" * 64
        write(path, data)
        add_controls(self.out, self.report)
        self.assertEqual((self.report["g1"]["status"], self.report["status"]), ("G1_PASS", "G11_FAIL"))
        self.assertFalse(self.report["controls"]["d_h_history_equal"])
        self.assertFalse(self.report["controls"]["H"]["b1_c_equal_inputs"])

    def test_unstable_native_trace_invalidates_replay(self):
        path = self.out / "B2" / "worker.json"
        data = json.loads(path.read_text())
        data["layer0"]["D"]["query"] = "b" * 64
        write(path, data)
        add_controls(self.out, self.report)
        self.assertEqual((self.report["g1"]["status"], self.report["status"]), ("G1_PASS", "G11_INVALID"))
        self.assertFalse(self.report["controls"]["D"]["b1_b2_equal"])

    def test_split_drift_preserves_verdict_but_native_drift_invalidates_it(self):
        path = self.out / "C" / "helper.json"
        data = json.loads(path.read_text())
        data["layer0"]["H"].update(attention="c" * 64, o_input="c" * 64)
        write(path, data)
        changed = struct.pack("<4H", 0x3F80, 0x3F80, 0x3F80, 0x4000)
        (self.out / "C" / "layer-01.bin").write_bytes(changed)
        add_controls(self.out, self.report)
        self.assertEqual((self.report["g1"]["status"], self.report["status"]), ("G1_REVIEW", "G11_DIFF"))
        h = self.report["controls"]["H"]
        self.assertEqual(h["b1_c_different_stages"], ["attention", "o_input"])
        self.assertTrue(h["b1_c_equal_inputs"] and h["c2_equals_c_attention"])
        (self.out / "B2" / "layer-01.bin").write_bytes(changed)
        add_controls(self.out, self.report)
        self.assertEqual((self.report["g1"]["status"], self.report["status"]), ("G1_REVIEW", "G11_INVALID"))


if __name__ == "__main__":
    unittest.main()
