# SPDX-License-Identifier: Apache-2.0
"""Offline contract tests. No device, vLLM, socket or model is needed."""

from __future__ import annotations

import importlib
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch

import launch_g0
from live_link import LAYER_ELEMENTS, LAYERS, exchange, save


class Buffer:
    """Each simulated layer is a constant. Keep one scalar per layer."""

    def __init__(self, size, **_):
        self.n, self.width = size
        self.values = [None] * self.n

    def __getitem__(self, i):
        class Row:
            def fill_(row, value):
                self.values[i] = value

            def __eq__(row, other):
                return NS(all=lambda: NS(item=lambda: self.values[i] == other))

        return Row()

    def numel(self):
        return self.n * self.width

    def element_size(self):
        return 2


class Stub:
    def execute_model(self, scheduler_output):
        self.calls += 1
        return scheduler_output


class G0Test(unittest.TestCase):
    def test_sequence_and_corruption(self):
        fake = NS(empty=Buffer, bfloat16="bf16", npu=NS(current_stream=lambda: NS(synchronize=lambda: None)))
        self.assertEqual((LAYERS, LAYER_ELEMENTS), (28, 4194304))
        for rank in [0, 1]:
            for corrupt in [False, True]:
                seen = []

                def collective(tensor, src, stream, seen=seen, rank=rank, corrupt=corrupt):
                    i = len(seen)
                    seen.append(src)
                    if src == 0:
                        if rank == 1:
                            tensor.fill_(i + 1 + int(corrupt))
                    elif rank == 0:
                        tensor.values = [70 + j + int(corrupt) for j in range(28)]

                comm = NS(broadcast=collective, rank=rank, device=0)
                with patch.dict(sys.modules, {"torch": fake}):
                    if corrupt:
                        with self.assertRaises(RuntimeError):
                            exchange(comm, lambda: "result")
                    else:
                        self.assertEqual(exchange(comm, lambda: "result"), ("result", 224))
                self.assertEqual(seen, [0] * 28 + [1])

    def test_original_forward_once_and_cleanup(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(Path, "cwd", return_value=Path(tmp) / "01-S"),
            patch.dict(sys.modules, {"vllm_ascend.worker.worker": NS(NPUWorker=Stub)}),
        ):
            module = importlib.import_module("live_worker")
            folder = Path(tmp) / "g0"
            folder.mkdir()
            worker = module.LiveWorker()
            worker.calls = 0
            full = NS(num_scheduled_tokens={"rid": 4096, "peer": 1})
            partial = NS(num_scheduled_tokens={"other": 4079})
            self.assertIs(worker.execute_model(full), full)
            save(folder / "armed.json", {"port": 1})
            self.assertIs(worker.execute_model(partial), partial)
            self.assertFalse((folder / "open.json").exists())
            closed = []
            module.inspect_runner = lambda worker: {}
            module.owner_state = lambda worker: {"world": 1}
            module.stack = lambda: (None, Stub, Stub)
            module.open_comm = lambda rank, port: NS(close=lambda: closed.append(rank))
            module.exchange = lambda comm, forward: (forward(), 224)
            self.assertIs(worker.execute_model(full), full)
            self.assertIs(worker.execute_model(full), full)
            self.assertEqual(worker.calls, 4)
            self.assertEqual(closed, [0])
            self.assertEqual(launch_g0.read(folder / "worker.json")["batch"], 4097)

    def test_reject_wrong_request_topology_or_payload(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            opts = NS(out=root, d_device=9, helper_device=10)
            (root / "01-S").mkdir()
            (root / "g0").mkdir()
            (root / "SUCCESS").touch()
            row = dict(
                request_id="rid",
                round=1,
                role="append",
                ok=True,
                final_route="decoder_local",
                n_tokens=32,
                admission_fallback=False,
                output_sha256="dummy",
            )
            (root / "01-S" / "requests.jsonl").write_text(json.dumps(row) + "\n")
            obs = dict(
                request_id="rid",
                round=1,
                reason="candidate",
                local_hit=8192,
                start=8192,
                prompt=12288,
                scheduled=4096,
                block=128,
                would_owner=2048,
                would_helper=2048,
                generating_peers=8,
            )
            save(root / "summary.json", {"shadow": {"observations": [obs]}})
            save(root / "g0" / "helper.json", {"visible": "10", "pid": 2, "received_mib": 224})
            state = dict(visible="9", pid=1)
            worker = dict(
                request="cmpl-rid-0",
                scheduled=4096,
                before=state,
                during=state,
                after=state,
                received_mib=224,
            )
            for bad in [{"request": "wrong"}, {"after": {}}, {"received_mib": 112}]:
                save(root / "g0" / "worker.json", {**worker, **bad})
                with self.assertRaises(RuntimeError):
                    launch_g0.verify(opts)
                self.assertFalse((root / "G0_PASS.json").exists())
            save(root / "g0" / "worker.json", worker)
            launch_g0.verify(opts)
            self.assertFalse(launch_g0.read(root / "G0_PASS.json")["split"])


if __name__ == "__main__":
    unittest.main()
