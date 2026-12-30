# SPDX-License-Identifier: Apache-2.0
"""Replay staggered admissions, exact ACL graphs, steady windows and invalid scheduler traces on CPU."""

import importlib
import json
import os
from types import SimpleNamespace as NS
from unittest.mock import patch

from g1_verify import digest
from g5_plan import save
from g541_plan import PROMPT, prompt
from g541_receipt import validate_receipt
from test_g2_worker import WorkerFixture
from test_g536_worker import Manager, Mode, execute

SNAPSHOT = dict(free_bytes=780 << 20, total_bytes=64 << 30, peak_allocated_bytes=62 << 30)


def fixture(spec, trial, ids, offsets, times_ns):
    """Make a raw 73-step receipt from 65 measured clocks and their first output offsets."""
    graph = spec["mode"] == "graph"
    period = times_ns[1] - times_ns[0]
    record = dict(
        trial=trial,
        mode=spec["mode"],
        device=spec["d_device"],
        captured=spec["loads"] if graph else [],
        kv_blocks=spec["kv_blocks"],
        hccl_mb=spec["hccl_mb"],
        ids=ids,
        prompts=[digest(prompt(trial["seed"], i)) for i in range(trial["load"])],
        positions=[[PROMPT + off - 1 + step - 8 for off in offsets] for step in range(73)],
        times_ns=[times_ns[0] - i * period for i in range(8, 0, -1)] + list(times_ns),
        replays=[graph] * 73,
    )
    if max(spec["loads"]) > 24:
        record.update(max_num_seqs=max(spec["loads"]), budget=spec["budget"], npu_memory=SNAPSHOT.copy())
    return record


def _run(worker, output, phase="decode"):
    return execute(worker, True, output, phase=phase)


def _output(positions=None, new=(), *, transfer=False):
    positions = positions or {}
    cached = NS(req_ids=list(positions), num_computed_tokens=list(positions.values()))
    sizes = dict.fromkeys(positions, 1)
    if not transfer:
        sizes.update({r.req_id: 1 for r in new})
    return NS(
        scheduled_new_reqs=new,
        scheduled_cached_reqs=cached,
        total_num_scheduled_tokens=sum(sizes.values()),
        num_scheduled_tokens=sizes,
    )


class TestG541Worker(WorkerFixture):
    def setUp(self):
        super().setUp()
        self.module = importlib.import_module("g541_worker")
        self.stack.enter_context(patch.object(self.module.NPUWorker, "execute_model", _run))
        self.stack.enter_context(patch.dict(os.environ, ASCEND_RT_VISIBLE_DEVICES="11", HCCL_BUFFSIZE="80"))
        self.root = self.folder.parent
        self.clock = self.stack.enter_context(patch.object(self.module.time, "monotonic_ns", return_value=10**9))

    def make_worker(self, mode="graph", max_load=24):
        limit = max(24, max_load)
        self.spec = dict(
            mode=mode,
            loads=[1, 2, max_load],
            d_device=11,
            kv_blocks=3 * limit + 12,
            budget=512 if limit > 24 else 8192,
            hccl_mb=80,
            timeout=6,
        )
        save(self.root / "plan.json", self.spec)
        worker = self.module.G541Worker()
        self.manager = Manager(self.spec["loads"] if mode == "graph" else [])
        worker.model_runner = NS(cudagraph_manager=self.manager)
        worker.vllm_config = NS(
            parallel_config=NS(tensor_parallel_size=1, data_parallel_size=1),
            model_config=NS(enforce_eager=mode == "eager"),
            compilation_config=NS(mode=0),
            cache_config=NS(kv_cache_memory_bytes=self.spec["kv_blocks"] * (12 << 20), block_size=128),
            scheduler_config=NS(async_scheduling=False, max_num_seqs=limit, max_num_batched_tokens=self.spec["budget"]),
            speculative_config=None,
        )
        return worker

    def begin(self, index=0, load=2):
        self.trial = dict(index=index, seed=39987 + index, warmup=False, load=load)
        self.path = self.root / f"{index:03d}" / "worker.json"
        self.path.parent.mkdir(exist_ok=True)
        save(self.root / "current.json", self.trial)
        return [NS(req_id=f"r{i}", prompt_token_ids=prompt(self.trial["seed"], i)) for i in range(load)]

    def capture(self, w, offsets):
        ids = [f"r{i}" for i in range(len(offsets))]
        times = [2 * 10**9 + 20 * 10**6 * i for i in range(65)]
        expected = fixture(self.spec, self.trial, ids, offsets, times)
        for i, (stamp, position) in enumerate(zip(expected["times_ns"], expected["positions"])):
            self.assertFalse(self.path.exists())
            self.clock.return_value = stamp
            pairs = list(zip(ids, position))
            w.execute_model(_output(dict(pairs[::-1] if i % 2 else pairs)))
        self.assertFalse(self.path.exists())
        tail = w.execute_model(_output({"r0": 329}))
        self.assertEqual(tail.cg_mode, Mode.NONE)
        raw = json.loads(self.path.read_text())
        self.assertEqual(raw, expected)
        count = 65 if self.spec["mode"] == "graph" else 0
        self.assertEqual(
            validate_receipt(raw, self.spec, self.trial), dict(ids=ids, offsets=offsets, times_ns=times, replays=count)
        )
        tail = w.execute_model(_output({"r0": 330}))
        self.assertEqual(tail.cg_mode, Mode.NONE)
        self.assertEqual(json.loads(self.path.read_text()), raw)

    def test_graph_staggered_transfer_and_next_trial(self):
        worker = self.make_worker()
        first, second = self.begin()
        self.assertIsNone(worker.execute_model(_output(new=[second], transfer=True)))
        self.assertEqual(worker.execute_model(_output({"r1": 256})).cg_mode, Mode.NONE)
        worker.execute_model(_output({"r1": 257}, new=[first]))
        self.capture(worker, [9, 11])
        worker.execute_model(_output(new=self.begin(1, 1)))
        self.capture(worker, [9])
        self.assertEqual(self.manager.replays, [2] * 73 + [1] * 73)

    def test_eager_maximum_batch(self):
        worker = self.make_worker("eager")
        worker.execute_model(_output(new=self.begin(load=24)))
        self.capture(worker, [9] * 24)
        self.assertEqual(self.manager.replays, [])

    def test_high_load_graph_and_scheduler_limits(self):
        worker = self.make_worker(max_load=64)
        new = self.begin(load=64)
        scheduler = worker.vllm_config.scheduler_config
        for key, old_limit in (("max_num_seqs", 24), ("max_num_batched_tokens", 8192)):
            with (
                self.subTest(key=key),
                patch.object(scheduler, key, old_limit),
                self.assertRaisesRegex(ValueError, "scheduling"),
            ):
                worker.execute_model(_output(new=new))
        worker.execute_model(_output(new=new))
        with patch.object(self.module, "_memory_snapshot", return_value=SNAPSHOT) as snapshot:
            self.capture(worker, [9] * 64)
            snapshot.assert_called_once_with()
        self.assertEqual(self.manager.replays, [64] * 73)

    def test_reject_incomplete_windows(self):
        worker = self.make_worker()
        reqs = self.begin()
        worker.execute_model(_output(new=reqs))
        worker.execute_model(_output({"r0": 256, "r1": 256}))
        next_step = _output({"r0": 257, "r1": 257})
        for key, value in (
            ("preempted_req_ids", {"r1"}),
            ("finished_req_ids", {"r0"}),
            ("scheduled_spec_decode_tokens", {"r1": [1]}),
            ("total_num_scheduled_tokens", 1),
        ):
            with self.subTest(key=key), patch.object(next_step, key, value, create=True), self.assertRaises(ValueError):
                worker.execute_model(next_step)
        with self.assertRaisesRegex(ValueError, "overlapping"):
            worker.execute_model(_output(new=self.begin(1)))
        self.clock.return_value = 8 * 10**9
        with self.assertRaisesRegex(ValueError, "timed out"):
            worker.execute_model(next_step)
        self.assertFalse((self.root / "000" / "worker.json").exists())

    def test_wrong_prompt_and_missing_replay(self):
        worker = self.make_worker()
        reqs = self.begin()
        with patch.object(reqs[0], "prompt_token_ids", [1] * 256), self.assertRaisesRegex(ValueError, "prompt"):
            worker.execute_model(_output(new=reqs))
        worker.execute_model(_output(new=reqs))
        with self.assertRaisesRegex(ValueError, "Missing G5.36"):
            worker.execute_model(_output({"r0": 256, "r1": 256}), phase="skip")
        self.assertFalse(self.path.exists())
        self.assertNotIn("dispatch", vars(self.manager))
        self.assertNotIn("run_fullgraph", vars(self.manager))

    def test_guard_receipt(self):
        self.make_worker()
        self.begin()
        raw = fixture(self.spec, self.trial, ["a", "b"], [9, 63], list(range(1000, 1065)))
        for key, value in (
            ("times_ns", raw["times_ns"][:-1]),
            ("times_ns", [1] * 73),
            ("positions", raw["positions"][::-1]),
            ("positions", [[256 + i, 311 + i] for i in range(73)]),
            ("ids", ["a", "a"]),
            ("replays", [True] * 72 + [False]),
            ("captured", [1, 2]),
            ("prompts", raw["prompts"][::-1]),
        ):
            with self.subTest(key=key), self.assertRaises(ValueError):
                validate_receipt(dict(raw, **{key: value}), self.spec, self.trial)
