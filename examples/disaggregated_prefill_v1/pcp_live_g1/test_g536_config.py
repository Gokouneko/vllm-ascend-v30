# SPDX-License-Identifier: Apache-2.0
"""Exercise the G5.36 CLI and compare the paired service commands without accelerators."""

import io
import json
import os
import sys
import unittest
from contextlib import redirect_stderr
from unittest.mock import patch

import launch_g5
from g5_plan import trials
from test_g531 import _parse
from test_g534_plan import FLAGS

MOE = (*FLAGS, "--g535-moe")
GRAPH = (*MOE, "--g536-graph")


class TestG536Config(unittest.TestCase):
    def setUp(self):
        path = patch.object(sys, "path", sys.path[:])
        path.start()
        self.addCleanup(path.stop)

    def test_selection_and_isolation(self):
        for flags in (
            ("--g536-graph",),
            (*MOE, "--low-memory"),
            (*FLAGS, "--g536-graph"),
            ("--g535-moe", "--g536-graph"),
            (*MOE, "--graph-first"),
            (*GRAPH, "--g532-confirm"),
            (*GRAPH, "--gpu-memory-utilization", "0"),
        ):
            with self.subTest(flags=flags), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                _parse("/unused", *flags)
        previous = _parse("/unused", *MOE)
        self.assertFalse(hasattr(previous, "g536_graph") or hasattr(previous, "graph_first"))
        self.assertIn("g5_worker.G5Worker", launch_g5.services(previous)["d4"][0])
        parent = _parse("/unused", *GRAPH)
        self.assertTrue(parent.g536_graph)
        self.assertFalse(hasattr(parent, "graph_first"))
        with self.assertRaisesRegex(ValueError, "Select the G5.36 deployment"):
            launch_g5.services(parent)
        parent.g536_mode = "unexpected"
        with self.assertRaisesRegex(ValueError, "eager or graph"):
            launch_g5.services(parent)

    def test_low_memory(self):
        for smoke, owners, blocks in ((True, [11], 132), (False, [6, 11], 152)):
            with self.subTest(smoke=smoke), patch.dict(os.environ, HCCL_BUFFSIZE="200"):
                flags = ["--low-memory", "--devices", "6,7,10,11"]
                if smoke:
                    flags.append("--smoke")
                a = _parse("/unused", *GRAPH, *flags)
                self.assertEqual(a.g536_memory["owners"], owners)
                self.assertEqual(a.g536_memory["hccl_mb"], 80)
                self.assertEqual(a.gpu_memory_utilization, 0.975)
                for mode in ("eager", "graph"):
                    a.g536_mode = mode
                    services = launch_g5.services(a)
                    self.assertNotIn("--kv-cache-memory-bytes", services["prefiller"][0])
                    for d in a.devices:
                        cmd = services[f"d{d}"][0]
                        self.assertEqual(cmd.count("--kv-cache-memory-bytes"), 1)
                        value = int(cmd[cmd.index("--kv-cache-memory-bytes") + 1])
                        self.assertEqual(value, (blocks if d in owners else 132) * (12 << 20))
                        self.assertEqual("--compilation-config" in cmd, d in owners and mode == "graph")
                        self.assertEqual("--enforce-eager" in cmd, d not in owners or mode == "eager")
                        self.assertEqual(cmd[cmd.index("--max-num-batched-tokens") + 1], "8192")
        with patch.dict(os.environ, HCCL_BUFFSIZE="64"):
            a = _parse("/unused", *GRAPH, "--low-memory", "--gpu-memory-utilization", "0.97")
            self.assertEqual(a.g536_memory["hccl_mb"], 64)
            self.assertEqual(a.gpu_memory_utilization, 0.97)
        with patch.dict(os.environ, HCCL_BUFFSIZE="0"), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            _parse("/unused", *GRAPH, "--low-memory")

    def test_only_decoders_can_replay(self):
        for smoke, sizes in ((True, [4, 5]), (False, [4, 5, 16, 17])):
            with self.subTest(smoke=smoke):
                opts = ["--graph-first", "--devices", "6,7,10,11", "--gpu-memory-utilization", "0.91"]
                if smoke:
                    opts.append("--smoke")
                a = _parse("/unused", *GRAPH, *opts)
                self.assertTrue(a.graph_first)
                a.g536_mode = "eager"
                eager = launch_g5.services(a)
                seq = trials(vars(a))
                self.assertEqual(len(seq), 12 if smoke else 185)
                a.g536_mode = "graph"
                graph = launch_g5.services(a)
                self.assertEqual(trials(vars(a)), seq)
                self.assertEqual(graph.keys(), eager.keys())
                self.assertIn("--enforce-eager", graph["prefiller"][0])
                self.assertNotIn("--compilation-config", graph["prefiller"][0])
                for name, (cmd, device, url) in graph.items():
                    if device is None or name == "prefiller":
                        self.assertEqual(eager[name], graph[name])
                        continue
                    control, control_device, control_url = eager[name]
                    self.assertEqual((device, url), (control_device, control_url))
                    self.assertIn("--enforce-eager", control)
                    self.assertNotIn("--compilation-config", control)
                    self.assertNotIn("--enforce-eager", cmd)
                    self.assertEqual(cmd[cmd.index("--worker-cls") + 1], "g536_worker.G536Worker")
                    self.assertEqual(cmd[cmd.index("--gpu-memory-utilization") + 1], "0.91")
                    self.assertEqual(
                        json.loads(cmd[cmd.index("--compilation-config") + 1]),
                        dict(
                            mode=0,
                            cudagraph_mode="FULL_DECODE_ONLY",
                            decode_cudagraph_capture_request_sizes=sizes,
                            prefill_cudagraph_capture_token_sizes=[],
                        ),
                    )
                    # Undo only the intended graph settings. The remaining commands must be identical.
                    restored = cmd.copy()
                    pos = restored.index("--compilation-config")
                    del restored[pos : pos + 2]
                    pos = restored.index("--additional-config") + 1
                    extra = json.loads(restored[pos])
                    self.assertEqual(
                        extra.pop("ascend_compilation_config"),
                        dict(enable_npugraph_ex=False, enable_static_kernel=False, enable_super_kernel=False),
                    )
                    self.assertTrue(extra["scheduler_config"]["decoder_append_prefill_enable"])
                    restored[pos] = json.dumps(extra)
                    restored.insert(control.index("--enforce-eager"), "--enforce-eager")
                    self.assertEqual(restored, control)
