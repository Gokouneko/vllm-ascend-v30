# SPDX-License-Identifier: Apache-2.0
"""Simulate MRv2 padding, actual graph replays and the prime/mixed/reuse worker transitions."""

from __future__ import annotations

import importlib
import json
import os
from dataclasses import dataclass
from enum import Enum
from types import SimpleNamespace as NS
from unittest.mock import patch

import torch
from test_g2_worker import WorkerFixture


class Mode(Enum):
    NONE = 0
    FULL = 2
    FULL_DECODE_ONLY = (2, 0)


@dataclass(frozen=True)
class Descriptor:
    cg_mode: Mode
    num_tokens: int
    num_reqs: int
    uniform_token_count: int | None = None
    max_query_len: int | None = None


class Manager:
    def __init__(self, sizes):
        self.cudagraph_mode = Mode.FULL_DECODE_ONLY if sizes else Mode.NONE
        self.graphs = {Descriptor(Mode.FULL, n, n, 1): object() for n in sizes}
        self.replays = []

    def dispatch(self, num_reqs, num_tokens, uniform_token_count, num_active_loras, max_query_len=None):
        # A single request also fits the smallest graph. The worker must override it.
        if uniform_token_count == 1:
            for desc in self.graphs:
                if desc.num_reqs >= num_reqs:
                    return desc
        return Descriptor(Mode.NONE, num_tokens, num_reqs)

    def run_fullgraph(self, desc):
        self.replays.append(desc.num_reqs)
        return self.graphs[desc]


def execute(worker, active, output, *, phase):
    manager = worker.model_runner.cudagraph_manager
    sizes = output.num_scheduled_tokens
    n = len(sizes)
    if n == 0:
        return None
    q = max(sizes.values())
    desc = manager.dispatch(n, sum(sizes.values()), 1 if q == 1 else None, num_active_loras=0, max_query_len=q)
    if phase == "prime":
        worker._g2_prefix = object()
    elif phase in ("mixed", "continuation"):
        worker._g2_step = object()
    elif phase == "reuse":
        worker._g2_done = True
    if desc.cg_mode is Mode.FULL and phase != "skip":
        manager.run_fullgraph(desc)
    return desc


class TestG536Worker(WorkerFixture):
    def setUp(self):
        super().setUp()
        self.graph = importlib.import_module("g536_worker")
        self.stack.enter_context(patch.object(self.graph.G5Worker, "_execute_selected", execute))

    def make_worker(self, load=4, *, eager=False, smoke=False):
        w = self.graph.G536Worker()
        sizes = [] if eager else [4, 5] if smoke else [4, 5, 16, 17]
        w.model_runner = NS(cudagraph_manager=Manager(sizes))
        w.vllm_config = NS(
            model_config=NS(enforce_eager=eager, dtype=torch.bfloat16, model="tiny"),
            parallel_config=NS(tensor_parallel_size=1, data_parallel_size=1, prefill_context_parallel_size=1),
            compilation_config=NS(mode=0),
            kv_transfer_config=NS(kv_role="kv_consumer", kv_connector="MooncakeConnectorV1"),
            scheduler_config=NS(async_scheduling=False),
            speculative_config=None,
        )
        w._spec = dict(g536_graph=True, g535_moe=True, g535_smoke=smoke, g536_mode="eager" if eager else "graph")
        w._rank, w._index, w._device = 0, 4, 7
        w._g2_plan, w._g2_folder = dict(background=load), self.folder
        w._g2_step, w._g2_done = None, False
        return w

    def step(self, w, sizes, phase="decode", active=True):
        output = NS(
            num_scheduled_tokens=dict(enumerate(sizes)),
            total_num_scheduled_tokens=sum(sizes),
            scheduled_new_reqs=[object()] if phase in ("new", "mixed", "reuse") else [],
        )
        try:
            return w._execute_selected(active, output, phase=phase)
        finally:
            manager = w.model_runner.cudagraph_manager
            self.assertNotIn("dispatch", vars(manager))
            self.assertNotIn("run_fullgraph", vars(manager))

    def test_owner_paths(self):
        for load, smoke, eager in ((4, True, False), (4, False, False), (16, False, False), (16, False, True)):
            with self.subTest(load=load, smoke=smoke, eager=eager):
                w = self.make_worker(load, smoke=smoke, eager=eager)
                manager = w.model_runner.cudagraph_manager
                self.assertEqual(self.step(w, [1], "prime"), Descriptor(Mode.NONE, 1, 1))
                self.assertEqual(self.step(w, [1] * load, "new").cg_mode, Mode.NONE)
                self.assertEqual(self.step(w, [1] * (load + 1)).cg_mode, Mode.NONE)
                self.step(w, [1] * load)
                mixed = self.step(w, [1] * load + [4096], "mixed")
                self.assertEqual(mixed, Descriptor(Mode.NONE, load + 4096, load + 1))
                self.step(w, [1] * (load + 1))
                self.step(w, [1] * load)
                self.assertEqual(self.step(w, [1]).cg_mode, Mode.NONE)
                self.assertEqual(self.step(w, [128], "reuse"), Descriptor(Mode.NONE, 128, 1))
                self.assertEqual(manager.replays, [] if eager else [load, load + 1, load])
                record = json.loads((self.folder / "g536.json").read_text())
                count = dict(steps=1, replays=int(not eager))
                self.assertEqual(record["before"], {str(load): count})
                self.assertEqual(record["after"], {str(load): count, str(load + 1): count})
                self.assertEqual([record[k + "_tokens"] for k in ("prime", "mixed", "reuse")], [1, 4096 + load, 128])

    def test_g540_owner_capacity(self):
        for load, suffix, sequences, budget in ((24, 2048, 25, 2176), (32, 2048, 33, 2176), (4, 8192, 24, 8320)):
            w = self.make_worker(load)
            w._spec.update(g540_load=True, owner_loads=[load], lengths=[suffix], budget=budget)
            w.model_runner.cudagraph_manager = Manager([load, load + 1])
            scheduler = w.vllm_config.scheduler_config
            scheduler.max_num_batched_tokens = budget
            scheduler.max_num_seqs = load
            with self.assertRaisesRegex(ValueError, "mixed-step capacity"):
                self.graph.runtime(w)
            scheduler.max_num_seqs = sequences
            sample = dict(total_bytes=64 << 30, free_bytes=675 << 20, peak_allocated_bytes=60 << 30)
            with patch.object(self.graph, "_memory_snapshot", return_value=sample) as snapshot:
                self.step(w, [1], "prime")
                self.step(w, [1] * load)
                mixed = self.step(w, [1] * load + [suffix], "mixed")
                self.assertEqual(mixed, Descriptor(Mode.NONE, load + suffix, load + 1))
                self.step(w, [1] * (load + 1))
                snapshot.assert_not_called()
                self.step(w, [128], "reuse")
                snapshot.assert_called_once_with()
            record = json.loads((self.folder / "g536.json").read_text())
            self.assertEqual(record["npu_memory"], sample)
            self.assertEqual((record["max_num_seqs"], record["budget"]), (sequences, budget))
            self.assertEqual(w.model_runner.cudagraph_manager.replays, [load, load + 1])

    def test_g539_replays_only_decode_around_consecutive_eager_chunks(self):
        from g536_verify import check_receipt

        for chunks, eager, four in ((1, False, False), (2, True, False), (4, False, False), (4, False, True)):
            with self.subTest(chunks=chunks, eager=eager, four=four):
                w = self.make_worker(eager=eager)
                w._spec.update(g539_chunked=True, chunks=chunks, g539_four_streams=four)
                if four:
                    with self.assertRaisesRegex(ValueError, "Unexpected G5.36 captures"):
                        self.graph.runtime(w)
                    w.model_runner.cudagraph_manager = Manager([4, 5])
                trial = dict(index=w._index, owner=w._device, background=4, suffix=8192, chunks=chunks)
                self.step(w, [1], "prime")
                self.step(w, [1] * 4)
                for j in range(chunks):
                    desc = self.step(w, [1] * 4 + [8192 // chunks], "continuation" if j else "mixed")
                    self.assertEqual(desc.cg_mode, Mode.NONE)
                for _ in range(31):
                    self.step(w, [1] * 5)
                self.step(w, [128], "reuse")
                record = check_receipt(self.folder, w._spec, trial)
                self.assertEqual(w.model_runner.cudagraph_manager.replays, [] if eager else [4] + [5] * 31)
                self.assertEqual(record["mixed_steps"], [4 + 8192 // chunks] * chunks)
                record["mixed_steps"].pop()
                self.graph.save(self.folder / "g536.json", record)
                with self.assertRaisesRegex(ValueError, "mixed steps"):
                    check_receipt(self.folder, w._spec, trial)

    def test_helper_and_inactive(self):
        w = self.make_worker()
        w._rank = 1
        self.assertIsNone(self.step(w, []))
        self.assertEqual(self.step(w, [1]).cg_mode, Mode.NONE)
        self.assertEqual(self.step(w, [1] * 4, active=False).cg_mode, Mode.NONE)
        self.assertFalse(hasattr(w, "_g536_record"))

    @patch.dict(os.environ, HCCL_BUFFSIZE="80")
    def test_low_memory_roles(self):
        for device, eager, blocks in ((5, True, 132), (4, False, 152), (7, False, 152)):
            w = self.make_worker(eager=eager)
            w._device = device
            w._spec.update(
                g536_mode="graph",
                g536_low_memory=True,
                g536_memory=dict(owners=[4, 7], hccl_mb=80, owner_blocks=152, helper_blocks=132),
            )
            cfg = w.vllm_config.cache_config = NS(kv_cache_memory_bytes=blocks * (12 << 20), block_size=128)
            with patch.object(cfg, "block_size", 64), self.assertRaisesRegex(ValueError, "budget"):
                self.graph.runtime(w)
            with patch.dict(os.environ, HCCL_BUFFSIZE="200"), self.assertRaisesRegex(ValueError, "budget"):
                self.graph.runtime(w)
            self.assertEqual(self.graph.runtime(w)["mode"], "eager" if eager else "graph")

    def test_runtime_guard(self):
        w = self.make_worker()
        manager = w.model_runner.cudagraph_manager
        for obj, key, value in (
            (manager, "cudagraph_mode", Mode.NONE),
            (manager, "graphs", Manager([4, 5]).graphs),
            (w.vllm_config.compilation_config, "mode", 3),
            (w.vllm_config.parallel_config, "tensor_parallel_size", 2),
            (w.vllm_config.model_config, "enforce_eager", True),
        ):
            with self.subTest(key=key), patch.object(obj, key, value), self.assertRaises(ValueError):
                self.step(w, [1], "prime")
        self.assertFalse(hasattr(w, "_g536_decode_only"))

    def test_missing_replay_and_abort_restore_methods(self):
        w = self.make_worker()
        self.step(w, [1], "prime")
        with self.assertRaisesRegex(ValueError, "Missing G5.36"):
            self.step(w, [1] * 4, "skip")
        with (
            patch.object(Manager, "run_fullgraph", side_effect=RuntimeError("aborted")),
            self.assertRaises(RuntimeError),
        ):
            self.step(w, [1] * 4)
        self.assertEqual(w._g536_record["before"], {})
        del w.model_runner.cudagraph_manager.graphs[Descriptor(Mode.FULL, 4, 4, 1)]
        with self.assertRaisesRegex(ValueError, "missing exact"):
            self.step(w, [1] * 4)

    def test_legacy_eager_guard(self):
        g1 = importlib.import_module("g1_worker")
        w = self.make_worker()
        legacy = self.graph.G5Worker()
        legacy.vllm_config = w.vllm_config
        with (
            patch.dict(os.environ, ASCEND_RT_VISIBLE_DEVICES="7"),
            patch.object(g1.dist, "is_initialized", return_value=True),
            patch.object(g1.dist, "get_world_size", return_value=1),
            patch.object(g1.dist, "get_rank", return_value=0),
        ):
            with self.assertRaises(RuntimeError):
                g1.owner_state(w, "tiny")
            self.step(w, [1], "prime")
            self.assertEqual(g1.owner_state(w, "tiny")["visible"], "7")
            with self.assertRaises(RuntimeError):
                g1.owner_state(legacy, "tiny")
            legacy.vllm_config.model_config.enforce_eager = True
            self.assertEqual(g1.owner_state(legacy, "tiny")["visible"], "7")
