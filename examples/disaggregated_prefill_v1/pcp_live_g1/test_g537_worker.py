# SPDX-License-Identifier: Apache-2.0
"""CPU simulation of repeated appends sharing a prefix, a decoder load and one PCP link."""

import importlib
import json
from contextlib import ExitStack, contextmanager, nullcontext
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import g5_plan
import g517_link
import torch
from g1_split import Layout
from g1_verify import digest
from g5_link import _GroupWire, _LogicalComm
from g536_readback import OwnerReferences
from test_g2_worker import Runner, WorkerFixture
from test_g535_worker import Qwen3MoeForCausalLM
from test_g536_worker import Manager, execute

# Keep the real sequence, cache block and replay sizes. Scale down the layer and head dimensions.
CFG = Layout(layers=2, kv_heads=1, dim=1)
BG = {f"bg{i}": 1 for i in range(4)}


def run_graph(worker, output):
    return execute(worker, True, output, phase="skip" if output.skip else "decode")


def wire_for(route, rank, audit=True):
    comm = NS(
        device=torch.device("cpu"),
        rank=route.members.index(route.order[rank]),
        world_size=4,
        broadcast=lambda tensor, src, stream: tensor.zero_(),
    )
    wire = _GroupWire(_LogicalComm(comm, route, route.order[rank]), CFG, 4)
    wire.warm.calls = len(wire.warm.wire)
    wire.configure_hot("gather", audit=audit)
    wire.lifecycle = {"resident": True}
    return wire


def exchange(hot, rank, token):
    ids = torch.full((4096,), token) if rank == 0 else None
    hot(0, (4096,), ids)
    payload = torch.full(CFG.shape(1024), token, dtype=torch.bfloat16)
    for index in range(CFG.layers):
        hot.exchange_layer(index, rank, payload)
    hot(3, (1, CFG.hidden))


@contextmanager
def simulate_forward(step):
    yield
    step.pages = torch.arange(96)
    step.sampled = True
    step.record.update(committed=True)
    if step.split:
        exchange(step.channel, 0, step.tokens[-1])
        audit = step.record["g512"]
        step.written = OwnerReferences(CFG, audit["check"])
        audit["reference_storage"] = step.written.storage
        for layer in step.layers:
            suffix = layer.kv_cache[:, 64:].flatten(1, 2)
            suffix.fill_(step.tokens[-1])
            step.written.append(suffix.unbind(0))


class TestG537Worker(WorkerFixture):
    def setUp(self):
        super().setUp()
        self.g5 = importlib.import_module("g5_worker")
        self.worker_cls = importlib.import_module("g537_worker").G537Worker
        self.pool = g5_plan.groups.FixedGroups(range(4, 8), {4096: 4})
        self.stack.enter_context(
            patch.object(torch, "npu", NS(current_stream=lambda: NS(synchronize=lambda: None)), create=True)
        )
        self.stack.enter_context(
            patch.object(g517_link, "_bind", return_value=lambda send, recv, stream: recv.copy_(send.expand_as(recv)))
        )

    def owner(self, injections=2, check="batched"):
        model = Qwen3MoeForCausalLM()
        model.model.layers = model.model.layers[: CFG.layers]
        for block in model.model.layers:
            block.self_attn.attn.kv_cache = torch.zeros((2, 96, 128, 1, 1), dtype=torch.bfloat16)
        w = self.w = self.worker_cls()
        w.model_runner = NS(cudagraph_manager=Manager([4, 5, 16, 17]), get_model=lambda: model)
        w.vllm_config = NS(
            model_config=NS(enforce_eager=False),
            parallel_config=NS(tensor_parallel_size=1, data_parallel_size=1),
            compilation_config=NS(mode=0),
        )
        w._spec = w._active_spec = dict(
            g537_frequency=True,
            g536_graph=True,
            g536_mode="graph",
            g536_low_memory=True,
            g535_moe=True,
            g520=True,
            pad_projections=False,
        )
        w._rank, w._index, w._device = 0, 0, 7
        w._pool, w._cfg = self.pool, CFG
        mode = "B1" if check == "native" else "C"
        trial = dict(
            owner=7, mode=mode, suffix=4096, injections=injections, check=check, prefix_audit=check == "batched"
        )
        w._trials = [trial]
        w._route = g5_plan.resolve(self.pool, trial, 4096)
        w._g2_plan = dict(background=4, mode=mode, model="tiny")
        w._g2_folder = w._g2_root = self.folder
        w._g2_step, w._g2_done, w._g21_label = None, False, ""
        w._g2_stack = ExitStack()
        self.closed = Mock()
        w._g2_stack.callback(self.closed)
        w._wire = wire_for(w._route, 0, trial["prefix_audit"]) if mode == "C" else None
        w._g2_channel = w._wire.hot if w._wire else None
        w._g2_state = self.mod.owner_state(w, "tiny")
        w._g511_warm = {}
        self.prefix = torch.arange(64)

        def prime(call, plan, request):
            w._warm(self.folder, plan, model, request, None)
            return call()

        w._watch_prime = prime
        for ctx in (
            patch.object(self.mod, "G1", CFG),
            patch.object(self.g5, "owner_state", self.mod.owner_state),
            patch.object(self.g5.G5Worker, "_warm", side_effect=lambda *_: setattr(w, "_g2_prefix", self.prefix)),
            patch.object(self.g5, "projections", return_value=nullcontext(dict(g59_arm="tiny", g55={}))),
            patch.object(self.g5._MoeAppend, "model_step", simulate_forward),
            patch.object(Runner, "execute_model", run_graph),
        ):
            self.stack.enter_context(ctx)
        self.step({"prime": 1})
        self.step(BG)
        return w

    def step(self, sizes, req=None, skip=False):
        output = NS(
            num_scheduled_tokens=sizes,
            total_num_scheduled_tokens=sum(sizes.values()),
            scheduled_new_reqs=[] if req is None else [req],
            scheduled_cached_reqs=NS(req_ids=list(BG)),
            scheduled_spec_decode_tokens={},
            skip=skip,
        )
        return self.w._execute_selected(True, output)

    def append(self, i, armed=True):
        folder = self.folder / f"event-{i:02d}"
        folder.mkdir()
        self.ids = [7] * 8192 + [i + 1] * 4096
        if armed:
            self.mod.save(
                folder / "armed.json",
                dict(
                    **self.w._g2_plan,
                    prompt_sha256=digest(self.ids),
                    background_requests=[dict(request_id=x) for x in BG],
                ),
            )
        req = NS(req_id=f"append{i}", num_computed_tokens=8192, prompt_token_ids=self.ids)
        self.step({**BG, req.req_id: 4096}, req)
        self.assertIs(self.w._g2_step.prefix, self.prefix)
        return folder

    def decode(self, i, count=19):
        for _ in range(count):
            self.step({**BG, f"append{i}": 1})

    def reuse(self):
        self.step({"reuse": 128}, NS(req_id="reuse", num_computed_tokens=12288, prompt_token_ids=self.ids + [8] * 128))

    def exercise_owner(self, check, k):
        w = self.owner(k, check)
        for i in range(k):
            folder = self.append(i)
            if i < k - 1:
                self.closed.assert_not_called()
            self.decode(i)
            if i < k - 1:
                self.assertIsNone(w._g2_step.written)
            self.step(BG)
            self.assertFalse((folder / "worker.json").exists())
        self.closed.assert_called_once_with()
        self.assertIsNone(w._wire)
        self.reuse()
        self.assertTrue(w._g2_done)
        self.assertEqual(w._branches, [])
        record = json.loads((folder / "g536.json").read_text())
        self.assertEqual(record["after"]["5"], dict(steps=19 * k, replays=19 * k))
        for i in range(k):
            record = json.loads((self.folder / f"event-{i:02d}" / "worker.json").read_text())
            self.assertEqual(record["request"], f"append{i}")
            self.assertEqual(record["kv_checked"], check == "batched")
            self.assertEqual("gathered_sha256" in record.get("g515", {}), check == "batched")
            self.assertEqual("g510" in record, i == k - 1 and check != "native")
            self.assertEqual(record.get("reuse_hit"), 12288 if i == k - 1 else None)

    def test_owner_audit(self):
        self.exercise_owner("batched", 2)

    def test_single_append(self):
        self.exercise_owner("batched", 1)

    def test_owner_timing(self):
        self.exercise_owner("no_readback", 8)

    def test_native(self):
        self.exercise_owner("native", 4)

    def test_early_arrival(self):
        self.owner()
        self.append(0)
        self.decode(0, 18)
        with self.assertRaisesRegex(ValueError, "before the previous decode"):
            self.append(1)
        self.assertEqual(self.mod.read(self.folder, "skipped")["stage"], "branch")
        self.closed.assert_called_once_with()

    def test_unarmed(self):
        self.owner()
        self.append(0)
        self.decode(0)
        with self.assertRaisesRegex(ValueError, "Unarmed"):
            self.append(1, armed=False)

    def test_early_reuse(self):
        self.owner(1)
        self.append(0)
        self.decode(0, 18)
        with self.assertRaisesRegex(ValueError, "Missing G5.37"):
            self.reuse()

    def test_reuse_rejects_earlier_branch(self):
        self.owner()
        self.append(0)
        earlier = self.ids
        self.decode(0)
        self.append(1)
        self.decode(1)
        self.ids = earlier
        with self.assertRaisesRegex(ValueError, "exact append history"):
            self.reuse()

    def test_earlier_kv_corruption_fails_before_next_branch(self):
        w = self.owner()
        self.append(0)
        w._g2_step.layers[-1].kv_cache[1, -1].zero_()
        with self.assertRaisesRegex(RuntimeError, "KV readback mismatch"):
            self.decode(0, 1)
        self.assertEqual(w._branches, [])
        self.assertEqual(w._branch_index, 0)
        self.closed.assert_called_once_with()

    def test_missing_replay(self):
        self.owner()
        self.append(0)
        with self.assertRaisesRegex(ValueError, "Missing G5.36"):
            self.step({**BG, "append0": 1}, skip=True)

    def test_helper_keeps_warm_link_and_resets_hot_audit(self):
        wire = wire_for(self.pool.route(7, 4096), 1)
        warm, first = wire.warm, wire.hot
        with self.assertRaisesRegex(RuntimeError, "Incomplete G5 append"):
            wire.next_branch(True)
        exchange(first, 1, 1)
        wire.next_branch(True)
        self.assertIs(wire.warm, warm)
        self.assertIsNot(wire.hot, first)
        self.assertEqual(wire.hot.calls, 0)
        exchange(wire.hot, 1, 1)
        wire.finish()
        self.assertEqual(wire.hot.receipt()["kv_calls"], CFG.layers)
        self.assertEqual(first.receipt()["gathered_sha256"], wire.hot.receipt()["gathered_sha256"])
