# SPDX-License-Identifier: Apache-2.0
"""CPU integration of G5 worker selection, warmup, helper wakeup, sampling and reuse."""

from __future__ import annotations

import importlib
import os
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from copy import deepcopy
from functools import partial
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch

import g52_plan
import torch
from g1_verify import digest
from test_g2_execution import cpu_mixed
from test_g2_worker import WorkerFixture
from test_g5_execution import cpu_wires, extend_mixed


class Projection(torch.nn.Module):
    def forward(self, x):
        self.active = x.ne(0).any(dim=1)
        return x


def instrument(model):
    """Keep the tiny model unchanged numerically while exercising all three padded operators."""
    projections = []
    for layer in model.model.layers:
        attn = layer.self_attn
        attn.qkv_proj, attn.o_proj, layer.mlp = Projection(), Projection(), Projection()
        projections.extend((attn.qkv_proj, attn.o_proj, layer.mlp))

        def post_attention(module, args, output, layer=layer):
            return layer.mlp(layer.self_attn.o_proj(output))

        attn.attn.register_forward_hook(post_attention)
    return projections


class TestG5Worker(WorkerFixture):
    def test_wake_rejects_unrelated_or_expired_decode(self):
        g5 = importlib.import_module("g5_worker")
        worker = g5.G5Worker()
        worker._spec, worker._device, worker._index = dict(nonce="test"), 10, 0
        worker._trials = [dict(index=0)]
        worker._wake_request = worker._wake_digest = None
        ticket = g5.wake_id(worker._spec, worker._trials[0], 10)
        expected = g5.wake_prompt(ticket)
        original = "cmpl-" + ticket

        def new(name, prompt):
            req = NS(req_id=name, prompt_token_ids=prompt)
            return NS(num_scheduled_tokens={name: 1}, scheduled_new_reqs=[req])

        def cached(name, **kwargs):
            return NS(
                num_scheduled_tokens={name: 1},
                scheduled_new_reqs=[],
                scheduled_cached_reqs=NS(req_ids=[name]),
                **kwargs,
            )

        self.assertFalse(worker._wake_decode(new(original, expected[:-1] + [0])))
        self.assertFalse(worker._wake_decode(cached(original)))
        self.assertFalse(worker._wake_decode(new("cmpl-uuid", expected)))
        self.assertFalse(worker._wake_decode(cached("cmpl-uuid-other")))
        wrong = cached("cmpl-uuid")
        wrong.scheduled_cached_reqs.req_ids = ["other"]
        self.assertFalse(worker._wake_decode(wrong))
        mixed = cached("cmpl-uuid")
        mixed.num_scheduled_tokens["other"] = 1
        self.assertFalse(worker._wake_decode(mixed))
        self.assertTrue(worker._wake_decode(cached("cmpl-uuid")))
        with self.assertRaisesRegex(ValueError, "Ambiguous"):
            worker._wake_decode(new("cmpl-duplicate", expected))
        self.assertFalse(worker._wake_decode(cached("cmpl-uuid", finished_req_ids={"cmpl-uuid"})))
        self.assertIsNone(worker._wake_request)

    def test_pair(self):
        self.exercise(256, 2, pad=False)

    def test_four_way_padded_projections(self):
        self.exercise(512, 4, pad=True)

    def test_second_pair_owner_in_parallel_wave(self):
        self.exercise(2048, 2, pad=False, concurrent=True)

    def exercise(self, suffix, width, *, pad, concurrent=False):
        g5 = importlib.import_module("g5_worker")
        cfg = extend_mixed(self, half=suffix // 2)
        self.prompt[cfg.prefix :] = self.ids[2:].tolist()
        self.output.num_scheduled_tokens["append"] = suffix
        self.output.total_num_scheduled_tokens = len(self.ids)
        self.output.inputs = (self.ids, self.positions)
        expected = self.oracle([layer.kv_cache.clone() for layer in self.layers])
        root = self.folder.parent
        spec = dict(
            devices=list(range(8)),
            p_device=8,
            owners=[5, 4],
            lengths=[256, 512],
            rules="256:2,512:4",
            nonce="test",
            model="tiny",
            background=2,
            link_port=29587,
            timeout=5,
            pad_projections=pad,
        )
        if concurrent:
            spec.update(
                g52=True,
                experiment="G5",
                wake_match=g52_plan.WAKE_MATCH,
                owners=spec["devices"],
                lengths=[2048, 4096],
                rules=g52_plan.RULES,
                seed=19886,
            )
            waves = g52_plan.waves(spec)
            wave = waves[3]
            trial = wave[2]  # D5 initiates on [4, 5], while D1, D3 and D7 initiate in their own pairs.
            marker = g52_plan.selection(3, wave, g5.topology(spec))
        else:
            trial = next(t for t in g5.trials(spec) if t["mode"] == "C" and t["suffix"] == suffix)
            marker = dict(index=trial["index"])
        folder = g5.trial_dir(root, trial)
        folder.mkdir()
        g5.save(root / "plan.json", spec)
        g5.save(root / "current.json", marker)
        route = g5.resolve(g5.topology(spec), trial, suffix)
        self.assertEqual((route.width, route.owner), (width, 5))
        wires = cpu_wires(route, cfg)

        @contextmanager
        def link(selected, device, port, layout):
            self.assertEqual((selected, port, layout), (route, trial["port"], cfg))
            wire = wires[route.rank(device)]
            yield wire
            wire.finish()

        def state(worker, model):
            return dict(model=model, visible=str(worker._device))

        enter = self.stack.enter_context
        enter(patch.object(g5, "group_link", link))
        enter(patch.object(g5, "owner_state", state))
        enter(patch.object(self.mod, "owner_state", state))
        enter(patch.object(torch, "npu", NS(current_stream=lambda: NS(synchronize=lambda: None)), create=True))
        for name in ("GroupForward", "helper_forward"):
            enter(patch.object(g5.execution, name, partial(getattr(g5.execution, name), attention=cpu_mixed)))

        # Per-process cwd and visible device are read exactly once when each worker selects the trial.
        workers, projections = [], []
        models = [self.model] + [deepcopy(self.model) for _ in route.order[1:]]
        for device, model in zip(route.order, models):
            worker = g5.G5Worker()
            worker.vllm_config = NS()
            worker.model_runner = NS(get_model=lambda model=model: model)
            with (
                patch.object(Path, "cwd", return_value=root / f"d{device}"),
                patch.dict(os.environ, ASCEND_RT_VISIBLE_DEVICES=str(device)),
            ):
                self.assertTrue(worker._select())
            self.assertEqual((worker._rank, worker._route), (route.rank(device), route))
            workers.append(worker)
            projections.append(instrument(model))
        owner = workers[0]
        prime_md = NS(
            num_actual_tokens=1,
            causal=True,
            seq_lens_list=[cfg.prefix],
            actual_seq_lengths_q=[1],
            block_tables=self.md.block_tables[-1:],
            slot_mapping=torch.tensor([15]),
        )
        with ThreadPoolExecutor(max_workers=width - 1) as pool:
            tasks = []
            for device, worker in zip(route.order[1:], workers[1:]):
                worker.execute_model(NS(num_scheduled_tokens={"other": 1}, scheduled_new_reqs=[]))
                self.assertFalse((folder / f"join-{device}.json").exists())
                ticket = g5.wake_id(spec, trial, device)
                # The site rewrites X-Request-Id. Only the scheduled prompt identifies this engine request.
                engine_id = f"cmpl-random-{device}"
                request = NS(req_id=engine_id, prompt_token_ids=g5.wake_prompt(ticket))
                if pad:
                    request.prefill_token_ids, request.prompt_token_ids = request.prompt_token_ids, None
                worker.execute_model(NS(num_scheduled_tokens={engine_id: 1}, scheduled_new_reqs=[request]))
                self.assertFalse((folder / f"join-{device}.json").exists())
                wake = NS(
                    num_scheduled_tokens={engine_id: 1},
                    scheduled_new_reqs=[],
                    scheduled_cached_reqs=NS(req_ids=[engine_id]),
                )
                tasks.append(pool.submit(worker.execute_model, wake))
            try:
                for device in route.order[1:]:
                    join = g5.wait_record(folder, f"join-{device}", 5)
                    self.assertEqual(join["local_request"], f"cmpl-random-{device}")
                    self.assertEqual(
                        join["wake_prompt_sha256"], digest(g5.wake_prompt(g5.wake_id(spec, trial, device)))
                    )
                prime = NS(num_scheduled_tokens={"prime": 1}, inputs=(torch.tensor([7]), torch.tensor([7])))
                with (
                    patch.dict(self.metadata, dict.fromkeys(self.metadata, prime_md)),
                    patch.object(self.model, "forward", lambda *args: None),
                ):
                    owner.execute_model(prime)
                armed = dict(self.armed, port=trial["port"], prompt_sha256=digest(self.prompt))
                g5.save(folder / "armed.json", armed)
                if concurrent:
                    with ThreadPoolExecutor(max_workers=len(wave) - 1) as peers:
                        arrivals = []
                        for other in wave:
                            if other != trial:
                                g5.trial_dir(root, other).mkdir()
                                arrivals.append(peers.submit(g52_plan.rendezvous, root, 3, wave, other, 5))
                        owner.execute_model(self.output)
                        self.assertTrue(all(f.result() <= owner._g2_step.model_start for f in arrivals))
                else:
                    owner.execute_model(self.output)
                self.assertFalse(owner._g2_step.sampled)
                logits = owner.sample_tokens()
                self.assertTrue(torch.equal(logits, 2 * expected[[0, 1, -1]].float()))
                for task in tasks:
                    task.result(timeout=5)
            finally:
                if any(not task.done() for task in tasks):
                    (folder / "skipped.json").touch()

        self.assertIsNone(owner._g2_channel)
        self.assertFalse((folder / "worker.json").exists())
        # Subsequent decode runs locally with the original model hooks and no new collective.
        decode = NS(
            num_scheduled_tokens={"append": 1}, scheduled_new_reqs=[], inputs=(self.ids[-1:], self.positions[-1:])
        )
        with patch.object(self.model, "forward", return_value=expected[-1:]) as native:
            self.assertTrue(torch.equal(owner.execute_model(decode), expected[-1:]))
            native.assert_called_once_with(*decode.inputs)
        reuse = NS(req_id="reuse", prompt_token_ids=self.prompt + [1, 2], num_computed_tokens=cfg.end)
        owner.execute_model(NS(num_scheduled_tokens={"reuse": cfg.block}, scheduled_new_reqs=[reuse]))
        record = g5.read(folder, "worker")
        self.assertTrue(record["kv_checked"])
        self.assertEqual(record["reuse_hit"], cfg.end)
        self.assertEqual(record["top1"], logits.argmax(-1).tolist())
        self.assertEqual(record["visible"], "5")
        self.assertEqual(record["route"], g5.details(route))
        self.assertEqual(record["pad_projections"], pad)
        if concurrent:
            self.assertEqual(record["g52_wave"], 3)
            self.assertEqual(record["g52_ready_ns"], g5.read(folder, "g52-ready")["ready_ns"])
            self.assertLessEqual(record["g52_ready_ns"], record["mixed_start_ns"])
        self.assertEqual(record["counts"], [2 + route.shard] * cfg.layers)
        for rank, device in enumerate(route.order):
            self.assertTrue(workers[rank]._g2_done)
            if rank:
                helper = g5.read(folder, f"helper-{device}")
                self.assertEqual(helper["rank"], rank)
                self.assertEqual(helper["shard_sha256"], record["shard_hashes"][rank])
                self.assertEqual(helper["counts"], [route.shard] * cfg.layers)
                self.assertNotIn("top1", helper)
            rows = route.shard if rank else 2 + route.shard
            offset = 2 + rank * route.shard if pad and rank else 0
            active = torch.zeros(len(self.ids) if pad else rows, dtype=torch.bool)
            active[offset : offset + rows] = True
            for projection in projections[rank]:
                self.assertNotIn("forward", vars(projection))
                self.assertTrue(torch.equal(projection.active, active))

        if concurrent:
            # D5 is idle for the native control, then helps D4 as part of a wider group.
            g5.save(root / "current.json", g52_plan.selection(4, waves[4], g5.topology(spec)))
            self.assertFalse(owner._select())
            current = g52_plan.selection(5, waves[5], g5.topology(spec))
            bad = deepcopy(current)
            bad["by_device"]["5"] = bad["by_device"]["0"]
            g5.save(root / "current.json", bad)
            with self.assertRaisesRegex(ValueError, "membership"):
                owner._select()
            g5.save(root / "current.json", current)
            self.assertTrue(owner._select())
            self.assertEqual((owner._route.members, owner._rank), ((4, 5, 6, 7), 1))
            g5.save(root / "current.json", g52_plan.selection(6, waves[6], g5.topology(spec)))
            with self.assertRaisesRegex(ValueError, "during a trial"):
                owner._select()
            return

        # D4 may initiate the next append in exactly the same physical group.
        next_trial = next(t for t in g5.trials(spec) if t["mode"] == "C" and t["suffix"] == suffix and t["owner"] == 4)
        g5.save(root / "current.json", dict(index=next_trial["index"]))
        for worker in workers:
            self.assertTrue(worker._select())
            self.assertEqual(worker._route.members, route.members)
            self.assertEqual(worker._rank == 0, worker._device == 4)
            self.assertFalse(hasattr(worker, "_g2_prefix"))
            self.assertIsNone(worker._g2_step)
            self.assertIsNone(worker._wake_request)
