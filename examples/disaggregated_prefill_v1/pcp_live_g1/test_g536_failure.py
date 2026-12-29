# SPDX-License-Identifier: Apache-2.0
"""G5.36 local failure extraction, without accelerators or service dependencies."""

import io
import json
import sys
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import g536_failure as failure


class TestFailureContext(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.devices = [4, 5, 6, 7]
        self.write("plan.json", dict(devices=self.devices, p_device=8, model="/private/model"))

    def write(self, name, content):
        (self.root / name).write_text(json.dumps(content) if isinstance(content, dict) else content)

    def context(self):
        result = failure.failure_context(self.root, self.devices, 8)
        self.assertNotIn("private", json.dumps(result))
        self.assertNotIn(str(self.root), json.dumps(result))
        return result

    def test_oom_physical_device_and_whitelist(self):
        trial = dict(index=1, owner=7, background=4, slot="audit")
        self.write("summary.json", dict(current=dict(**trial, prompt="private", request_id="private"), error="private"))
        self.write(
            "d4.log",
            "INFO num_blocks: 152\nprivate request\n"
            "RuntimeError: NPU out of memory. Tried to allocate 66.00 MiB (NPU 0; 61.00 GiB total capacity; "
            "59.69 GiB already allocated; 32.55 MiB free; 60.11 GiB reserved in total by PyTorch)\n",
        )
        self.write("d7.log", "INFO GPU KV cache size: 18,432 tokens\nprivate\n")
        self.write("prefiller.log", "INFO num_blocks=128, num_regions=48, registered_bytes=123456789\n")
        result = self.context()
        self.assertEqual(result["current"], trial)
        helper, missing, _, owner, prefiller = result["workers"]
        self.assertEqual(
            helper,
            dict(
                device=4, role="helper", oom=True, log_available=True, kv_blocks=152, requested_mib=66, free_mib=32.55
            ),
        )
        self.assertFalse(missing["log_available"])
        self.assertEqual((owner["device"], owner["role"], owner["kv_blocks"]), (7, "owner", 144))
        self.assertEqual((prefiller["device"], prefiller["role"], prefiller["kv_blocks"]), (8, "prefiller", 128))
        self.assertFalse(owner["oom"])

    def test_hccl_oom_records_reporting_device_without_inventing_allocator_data(self):
        self.devices = [6, 7, 10, 11]
        trial = dict(index=1, owner=11, background=16, suffix=8192, slot="audit")
        self.write("summary.json", dict(current=trial))
        self.write("d6.log", "RuntimeError: HCCL error: internal error\n")
        self.write("d10.log", "EngineDeadError: private\n")
        self.write("d11.log", "num_blocks=184\nRuntimeError: HCCL error: out of memory\nprivate\n")
        result = self.context()
        self.assertEqual(result["current"], trial)
        self.assertEqual([w["device"] for w in result["workers"] if w["oom"]], [11])
        self.assertEqual(
            result["workers"][3],
            dict(device=11, role="owner", oom=True, hccl_oom=True, log_available=True, kv_blocks=184),
        )

    def test_guard_is_not_proof_of_preemption(self):
        self.write("summary.json", dict(current=dict(index=4, owner=4, background=16, slot="native1")))
        self.write("d4.log", "Expected a single complete new append with active decodes and no preemption\n")
        self.write("d5.log", "Request private is preempted by PreemptionMode.RECOMPUTE\n")
        self.write("d6.log", "num_preemptions=0; 0 preempted requests\nGPU KV cache size: 123 tokens")
        a, b, c, *_ = self.context()["workers"]
        self.assertEqual(a["preemption_hint"], "mixed_step_guard")
        self.assertEqual(b["preemption_hint"], "logged")
        self.assertNotIn("preemption_hint", c)
        self.assertNotIn("kv_blocks", c)

    def test_large_file_samples_head_and_tail(self):
        with (self.root / "d6.log").open("wb") as stream:
            stream.write(b"\xffnum_blocks: 160\n")
            stream.seek(3 * failure._LIMIT)
            stream.write(b"\xfeprivate NPU out of memory. Tried to allocate 0.5 GiB (NPU 0; 1024 KiB free)\n")
        self.write("summary.json", "{" * 5000)
        self.write("prefiller.log", "NPU out of memory.\n")
        result = self.context()
        self.assertEqual(result["current"], {})
        row = result["workers"][2]
        self.assertEqual(
            (row["role"], row["kv_blocks"], row["requested_mib"], row["free_mib"]), ("decoder", 160, 512, 1)
        )
        self.assertTrue(result["workers"][-1]["oom"])
        self.assertNotIn("requested_mib", result["workers"][-1])

    def test_partial_files_and_unsafe_fields(self):
        self.write("summary.json", dict(current=dict(index=True, slot=["private"], owner=42, background="private")))
        (self.root / "d7.log").mkdir()
        result = self.context()
        self.assertEqual(result["current"], {})
        self.assertFalse(result["workers"][3]["log_available"])
        self.assertFalse(failure.failure_context(self.root, ["private", 4, 5, 6], 8)["workers"])
        self.write("summary.json", "private" * 200000)
        self.assertEqual(self.context()["current"], {})

    def test_cli_reads_only_deployment_and_rejects_malformed_plan(self):
        output = io.StringIO()
        with patch.object(sys, "argv", ["g536_failure.py", str(self.root)]), redirect_stdout(output):
            failure.main()
        self.assertEqual(json.loads(output.getvalue()), self.context())
        self.write("plan.json", '{"devices": ["private"')
        error = io.StringIO()
        with (
            patch.object(sys, "argv", ["g536_failure.py", str(self.root)]),
            redirect_stderr(error),
            self.assertRaises(SystemExit),
        ):
            failure.main()
        self.assertNotIn("private", error.getvalue())
        self.assertNotIn(str(self.root), error.getvalue())


if __name__ == "__main__":
    unittest.main()
