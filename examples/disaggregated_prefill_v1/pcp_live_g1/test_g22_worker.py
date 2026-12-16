# SPDX-License-Identifier: Apache-2.0
"""Run the resident D/H control loop with real mixed CPU attention and a native baseline stub."""

from __future__ import annotations

import importlib
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from copy import deepcopy
from functools import partial
from queue import Queue
from types import SimpleNamespace as NS
from unittest.mock import patch

import g22_helper
import torch
from g22_plan import protocol, trial_dir, trials
from test_g1_split import Wire
from test_g2_execution import cpu_mixed
from test_g2_layout import CFG
from test_g2_worker import WorkerFixture


class TestG22Worker(WorkerFixture):
    def setUp(self):
        super().setUp()
        self.module = mod = importlib.import_module("g22_worker")
        self.worker = mod.G22Worker()
        self.worker.model_runner = NS(get_model=lambda: self.model)
        self.stack.enter_context(patch.object(mod, "owner_state", return_value=dict(model="tiny", visible="9")))
        helper_model = deepcopy(self.model)
        self.helper = NS(model_runner=NS(get_model=lambda: helper_model), vllm_config=NS())
        self.ready = dict(model="tiny", visible="10", helper_model=True)
        mod.save(self.folder / "ready.json", self.ready)
        mod.save(self.folder / "g22.json", dict(**self.plan, pairs=2))
        queues = [Queue(), Queue()]
        self.d, self.h = (Wire(rank, queues) for rank in (0, 1))
        self.dlink = self.stack.enter_context(patch.object(mod, "link", return_value=nullcontext(self.d)))
        self.hlink = self.stack.enter_context(patch.object(g22_helper, "link", return_value=nullcontext(self.h)))
        engine = self.mod.execution
        self.stack.enter_context(
            patch.object(engine, "MixedForward", partial(engine.MixedForward, attention=cpu_mixed))
        )
        self.md_prime = NS(
            num_actual_tokens=1,
            causal=True,
            seq_lens_list=[CFG.prefix],
            actual_seq_lengths_q=[1],
            block_tables=self.md.block_tables[-1:],
            slot_mapping=torch.tensor([15]),
        )
        self.expected = self.oracle([layer.kv_cache.clone() for layer in self.layers])
        for t in trials(2):
            trial_dir(self.folder, t).mkdir(parents=True)

    def _prime(self, index):
        self.mod.save(self.folder / "current.json", trials(2)[index])
        prime = NS(num_scheduled_tokens={f"prime-{index}": 1}, inputs=(torch.tensor([7]), torch.tensor([7])))
        with (
            patch.dict(self.metadata, dict.fromkeys(self.metadata, self.md_prime)),
            patch.object(self.model, "forward", lambda *args: None),
        ):
            self.worker.execute_model(prime)

    def _native(self, *args):
        for layer in self.model.model.layers:
            layer.self_attn.qkv_proj(self.expected)
        return self.expected

    def _trial(self, trial):
        folder = trial_dir(self.folder, trial)
        mode, index = trial["mode"], trial["index"]
        self._prime(index)
        warm = self.mod.read(folder, "warm")
        self.assertEqual(warm["calls"], CFG.layers + 1 if not index else 0)
        self.mod.save(folder / "armed.json", {**self.armed, "mode": mode})
        output = deepcopy(self.output)
        rid = f"append-{index}"
        output.scheduled_new_reqs[0].req_id = rid
        output.num_scheduled_tokens[rid] = output.num_scheduled_tokens.pop("append")
        context = patch.object(self.model, "forward", self._native) if mode == "B1" else nullcontext()
        with context:
            self.worker.execute_model(output)
        logits = self.worker.sample_tokens()
        self.assertTrue(torch.equal(logits, 2 * self.expected[[0, 1, -1]].float()))
        reuse = NS(req_id=f"reuse-{index}", prompt_token_ids=self.prompt + [1, 2], num_computed_tokens=CFG.end)
        self.worker.execute_model(NS(num_scheduled_tokens={reuse.req_id: CFG.block}, scheduled_new_reqs=[reuse]))
        record = self.mod.read(folder, "worker")
        self.assertEqual(record["trial_index"], index)
        self.assertEqual(record["calls"], 0 if mode == "B1" else 2 * CFG.layers + 2)
        self.assertEqual(record["kv_checked"], mode == "C")
        self.assertEqual((self.folder / "release.json").exists(), index == len(trials(2)) - 1)
        self.assertFalse(hasattr(self.worker, "_g2_prefix"))

    def _run(self, corrupt=False):
        with ThreadPoolExecutor(max_workers=1) as pool:
            helper = pool.submit(
                g22_helper.run_helper, self.helper, {"request": "prime-0"}, self.plan["port"], lambda _: self.ready
            )
            try:
                for t in trials(2):
                    if corrupt and t["index"] == 3:
                        self.layers[0].kv_cache[0, 1, 0, 0, 0] += 1
                        with self.assertRaisesRegex(ValueError, "retained H prefix"):
                            self._prime(3)
                        with self.assertRaisesRegex(RuntimeError, "aborted"):
                            helper.result(timeout=5)
                        self.assertFalse((trial_dir(self.folder, t) / "entry.json").exists())
                        return
                    self._trial(t)
                result = helper.result(timeout=5)
            finally:
                if not helper.done():
                    (self.folder / "skipped.json").touch()
        self.assertTrue(self.worker._g2_done)
        self.assertEqual(result["release_request"], "reuse-5")
        self.assertEqual(result["calls"], len(protocol(CFG, 2)))
        self.assertEqual(result["rx_bytes"], self.d.tx_bytes)
        self.assertEqual(result["tx_bytes"], self.d.rx_bytes)
        self.dlink.assert_called_once()
        self.hlink.assert_called_once()

    def test_persistent_pair_sequence(self):
        self._run()

    def test_changed_prefix_aborts_before_collective(self):
        self._run(corrupt=True)
