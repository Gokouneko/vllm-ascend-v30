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

import g3_plan
import g4_plan
import g4a_plan
import g4b_plan
import g4c_plan
import g4g_plan
import g22_helper
import g31_plan
import g32_plan
import g33_plan
import g34_plan
import torch
from g1_verify import digest
from g11_trace import fingerprint
from g22_plan import trial_dir, trials
from test_g1_split import Wire
from test_g2_execution import cpu_mixed
from test_g2_layout import CFG
from test_g2_worker import WorkerFixture


class IdentityMLP(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.gate_up_proj = torch.nn.Identity()
        self.down_proj = torch.nn.Identity()

    def forward(self, x):
        return self.down_proj(self.gate_up_proj(x))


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
        self.sequence = trials(2)
        self.full = self.ids, self.positions, self.md.slot_mapping

    def _prime(self, index):
        self.mod.save(self.folder / "current.json", self.sequence[index])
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

    def _resize(self, suffix):
        n = suffix + 2
        self.ids, self.positions, self.md.slot_mapping = (x[:n] for x in self.full)
        self.md.num_actual_tokens = n
        self.md.actual_seq_lengths_q[-1] = n
        self.md.seq_lens_list[-1] = CFG.prefix + suffix
        self.prompt = [7] * CFG.prefix + self.ids[2:].tolist()
        self.output.scheduled_new_reqs[0].prompt_token_ids = self.prompt
        self.output.num_scheduled_tokens["append"] = suffix
        self.output.total_num_scheduled_tokens = n
        self.output.inputs = self.ids, self.positions
        self.armed.update(suffix=suffix, prompt_sha256=digest(self.prompt))
        self.pools = [layer.kv_cache.clone() for layer in self.layers]
        self.expected = self.oracle(self.pools)

    def _trial(self, trial):
        folder = trial_dir(self.folder, trial)
        mode, index = trial["mode"], trial["index"]
        self._prime(index)
        if "suffix" in trial:
            self._resize(trial["suffix"])
        warm = self.mod.read(folder, "warm")
        self.assertEqual(warm["calls"], CFG.layers + 1 if not index else 0)
        if "g4c_stream" in trial:
            self.assertEqual(self.worker._g2_plan["g4c_stream"], trial["g4c_stream"])
            self.armed["g4c_stream"] = trial["g4c_stream"]
        self.mod.save(folder / "armed.json", {**self.armed, "mode": mode})
        if mode == "AUTO":
            mode = self.auto_routes[index]
        output = deepcopy(self.output)
        rid = f"append-{index}"
        output.scheduled_new_reqs[0].req_id = rid
        output.num_scheduled_tokens[rid] = output.num_scheduled_tokens.pop("append")
        context = patch.object(self.model, "forward", self._native) if mode == "B1" else nullcontext()
        with context:
            self.worker.execute_model(output)
        logits = self.worker.sample_tokens()
        self.assertTrue(torch.equal(logits, 2 * self.expected[[0, 1, -1]].float()))
        reuse = NS(req_id=f"reuse-{index}", prompt_token_ids=self.prompt + [1, 2], num_computed_tokens=len(self.prompt))
        self.worker.execute_model(NS(num_scheduled_tokens={reuse.req_id: CFG.block}, scheduled_new_reqs=[reuse]))
        record = self.mod.read(folder, "worker")
        self.assertEqual(record["mode"], mode)
        self.assertEqual(record["trial_index"], index)
        self.assertEqual(record["calls"], 0 if mode == "B1" else 2 * CFG.layers + 2)
        self.assertEqual(record["kv_checked"], mode == "C")
        if "suffix" in trial and mode == "C":
            self.assertEqual(record["suffix"], trial["suffix"])
            if "layout" in trial:
                self.assertEqual(record["layout"], trial["layout"])
                begin = CFG.prefix + (CFG.half if trial["layout"] == "C" else CFG.half // 2)
                self.assertEqual(record["suffix_ids_sha256"], digest(self.prompt[begin : begin + CFG.half]))
            for layer, pool in zip(self.layers, self.pools):
                self.assertTrue(torch.equal(layer.kv_cache, pool))
        self.assertEqual((self.folder / "release.json").exists(), index == len(self.sequence) - 1)
        self.assertFalse(hasattr(self.worker, "_g2_prefix"))

    def _run(self, corrupt=False):
        for t in self.sequence:
            trial_dir(self.folder, t).mkdir(parents=True)
        request = {"request": "prime-0"}
        if "suffix" in self.sequence[0]:
            request["g3_trials"] = len(self.sequence)
        with ThreadPoolExecutor(max_workers=1) as pool:
            helper = pool.submit(g22_helper.run_helper, self.helper, request, self.plan["port"], lambda _: self.ready)
            try:
                for t in self.sequence:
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
        self.assertEqual(result["release_request"], f"reuse-{len(self.sequence) - 1}")
        expected = len(g3_plan.suite_wire(CFG, self.sequence))
        if hasattr(self, "auto_routes"):
            expected += list(self.auto_routes.values()).count("C") * (2 * CFG.layers + 2)
            self.assertEqual(self.d.wire, self.h.wire)
            self.assertEqual(len(self.d.wire), expected)
        self.assertEqual(result["calls"], expected)
        self.assertEqual(result["rx_bytes"], self.d.tx_bytes)
        self.assertEqual(result["tx_bytes"], self.d.rx_bytes)
        self.dlink.assert_called_once()
        self.hlink.assert_called_once()

    def test_persistent_pair_sequence(self):
        self._run()

    def test_g3_resizes_with_one_prefix(self):
        plan = dict(**self.plan, g3=True, lengths=[4, 8], backgrounds=[2], pairs=2)
        with patch.object(g3_plan, "SUFFIXES", (4, 8)):
            self.mod.save(self.folder / "g22.json", plan)
            self.sequence = g3_plan.trials(plan)
            self._run()

    def test_changed_prefix_aborts_before_collective(self):
        self._run(corrupt=True)

    def test_g31_switches_partitions_on_the_same_link(self):
        plan = dict(**self.plan, g3=True, g31=True, lengths=[8], backgrounds=[2], pairs=2)
        with (
            patch.object(g3_plan, "SUFFIXES", (8,)),
            patch.object(g31_plan, "LENGTHS", (8,)),
            patch.object(g31_plan, "BACKGROUNDS", (2,)),
        ):
            self.mod.save(self.folder / "g22.json", plan)
            self.sequence = g3_plan.suite_trials(plan)
            self.assertEqual([t["layout"] for t in self.sequence], list("ZCCZZC"))
            self._run()
        for t in self.sequence:
            helper = self.mod.read(trial_dir(self.folder, t), "helper")
            self.assertEqual(helper["layout"], t["layout"])

    def test_g32_changes_only_d_output_projection_height(self):
        plan = dict(**self.plan, g3=True, g32=True, lengths=[4096], backgrounds=[16], pairs=6)
        for t, trace in self._accuracy_run(plan, g32_plan, "g32", torch.nn.Identity):
            self.assertEqual(trace["o_rows"], [6 if t["g32_label"] == "C" else 10] * CFG.layers)

    def test_g33_preserves_attention_layout_and_cache_in_all_four_arms(self):
        plan = dict(**self.plan, g3=True, g33=True, lengths=[4096], backgrounds=[16], pairs=8)
        for t, trace in self._accuracy_run(plan, g33_plan, "g33", IdentityMLP):
            expected = {"B1": [10], "C": [6], "M": [10], "S": [4, 2]}[t["g33_label"]]
            self.assertEqual(trace["mlp_rows"], [expected] * CFG.layers)
            self.assertEqual(trace["replay_rows"], dict(repeat=expected[0], short=6, padded=10, head=4, decode=2))
            self.assertEqual(trace["replay"]["repeat"]["mlp_out"], trace["layers"][0]["mlp_out"])

    def test_g34_uses_identical_mlp_rows_with_and_without_trace(self):
        plan = dict(**self.plan, g3=True, g34=True, lengths=[4096], backgrounds=[16], pairs=8)
        for t, trace in self._accuracy_run(plan, g34_plan, "g34", IdentityMLP):
            expected = {"B1": [10], "M": [10], "S": [4, 2], "D16": [2, 4]}[t["g34_label"]]
            self.assertEqual(trace["mlp_rows"], [expected] * CFG.layers)
            if t["phase"] == "timing":
                self.assertEqual(set(trace), {"order", "mlp_rows"})
            else:
                self.assertEqual(trace["layers"][0]["gate_up_out"], trace["layers"][0]["mlp_in"])

    @staticmethod
    def _attach_projections(model, make_mlp):
        for block in model.model.layers:
            attn = block.self_attn
            attn.o_proj = torch.nn.Identity()
            block.mlp = make_mlp()
            attn.attn.register_forward_hook(lambda _m, _args, x, b=block: b.mlp(b.self_attn.o_proj(x)))

    def _instrument(self, make_mlp):
        self._attach_projections(self.model, make_mlp)

        def native(*args):
            for block in self.model.model.layers:
                attn = block.self_attn
                block.mlp(attn.o_proj(attn.qkv_proj(self.expected)))
            return self.expected

        self.stack.enter_context(patch.object(self, "_native", native))

    def test_g4r_layer_execution_with_and_without_instrumentation(self):
        plan = dict(**self.plan, g3=True, g4r=True, nonce="tiny")
        self.mod.save(self.folder / "g22.json", plan)
        self._instrument(IdentityMLP)
        self.sequence = []
        for phase in ("trace", "calibration"):
            for label in ("OS", "OM", "M", "S", "B1"):
                self.sequence.append(
                    dict(
                        index=len(self.sequence),
                        cell=0,
                        background=2,
                        pair=1,
                        suffix=8,
                        phase=phase,
                        mode="B1" if label == "B1" else "C",
                        g4_candidate=label if label != "B1" else "S",
                    )
                )
        with patch.object(g4_plan, "trials", return_value=self.sequence):
            self._run()
        for t in self.sequence:
            record = self.mod.read(trial_dir(self.folder, t), "worker")
            data, label = record["g4"], record["g4_label"]
            self.assertNotIn("append_state", data)
            self.assertEqual(data["o_rows"], [10 if label in ("OS", "OM", "B1") else 6] * CFG.layers)
            self.assertEqual(data["mlp_rows"], [[4, 2] if label in ("S", "OS") else [10]] * CFG.layers)
            if t["phase"] == "calibration":
                self.assertEqual(set(data), {"order", "o_rows", "mlp_rows"})
            else:
                self.assertEqual(data["layers"][0]["down_in"], data["layers"][0]["gate_up_out"])
                if label == "B1":
                    for k, v in g4_plan.REPLAYS.items():
                        self.assertEqual(data["replay"][k], [layer[v] for layer in data["layers"]])
                else:
                    self.assertNotIn("replay", data)

    def test_g4r_accuracy_reads_logical_append_halves_from_both_paths(self):
        plan = dict(**self.plan, g3=True, g4r=True, nonce="tiny", accuracy_only=True)
        self.mod.save(self.folder / "g22.json", plan)
        self._instrument(IdentityMLP)
        trial = dict(cell=0, background=2, pair=1, suffix=8, phase="trace", g4_candidate="M")
        self.sequence = [dict(trial, index=i, mode=mode) for i, mode in enumerate(("C", "B1"))]
        native = self._native

        def native_with_changed_value(*args):
            # Fill the native stub's cache and perturb only layer 1's second-half V.
            for layer, pool in zip(self.layers, self.pools):
                layer.kv_cache.copy_(pool)
            self.layers[1].kv_cache[1, 11, 1, 0, 0] += 1
            return native(*args)

        with (
            patch.object(g4_plan, "trials", return_value=self.sequence),
            patch.object(self, "_native", native_with_changed_value),
        ):
            self._run()
        split, baseline = [
            self.mod.read(trial_dir(self.folder, t), "worker")["g4"]["append_state"] for t in self.sequence
        ]
        # The final two blocks are deliberately reversed in the physical cache.
        expected = dict(last_hidden=fingerprint(self.expected[-1]))
        for side, blocks in (("d", [8, 9]), ("h", [11, 10])):
            for i, field in enumerate(("k", "v")):
                expected[f"{side}_{field}"] = [fingerprint(pool[i, blocks]) for pool in self.pools]
        self.assertEqual(split, expected)
        expected["h_v"][1] = fingerprint(self.layers[1].kv_cache[1, [11, 10]])
        self.assertNotEqual(split["h_v"][1], expected["h_v"][1])
        self.assertEqual(baseline, expected)

    def test_g4r_rejects_append_capture_in_timing(self):
        from g4r_probe import RecheckProbe

        record = dict(phase="calibration", g4_label="B1", accuracy_only=True, request="append", peers=["a", "b"])
        step = NS(record=record, split=False, n=2, layout=CFG)
        with self.assertRaisesRegex(ValueError, "requires a trace trial"):
            RecheckProbe(step, self.worker.model_runner, version="g4")

    def _native_mixed_attention(self, layer, query, key, value):
        # Exercise the full B1 forward so its two logical spans can be compared at each projection.
        k, v = (t.reshape(-1, CFG.kv_heads, CFG.dim) for t in (key, value))
        layer.impl.do_kv_cache_update(layer, k, v, layer.kv_cache, self.md.slot_mapping)
        return cpu_mixed(
            query.reshape(len(query), -1, CFG.dim),
            layer.kv_cache,
            self.md.block_tables,
            self.md.seq_lens_list,
            self.md.actual_seq_lengths_q,
            layer.impl.scale,
            CFG,
        )

    def _run_projection_trials(self, module, plan):
        self.mod.save(self.folder / "g22.json", plan)
        for model in (self.model, self.helper.model_runner.get_model()):
            self._attach_projections(model, IdentityMLP)
        for layer in self.layers:
            self.stack.enter_context(patch.object(layer, "forward", partial(self._native_mixed_attention, layer)))
        with (
            patch.object(module, "trials", return_value=self.sequence),
            patch.object(self, "_native", self.model.forward),
        ):
            self._run()
        return self.mod.read(trial_dir(self.folder, self.sequence[1]), "worker")

    def test_g4a_both_shards_match_the_native_logical_spans(self):
        plan = dict(**self.plan, g3=True, g4a=True, accuracy_only=True, nonce="tiny")
        trial = dict(cell=0, pair=1, background=2, suffix=8, phase="trace", accuracy_only=True)
        self.sequence = [
            dict(
                trial,
                index=i,
                mode="B1" if arm == "B1" else "C",
                append_arm=arm,
                g4_candidate="OM" if arm == "F" else "S",
            )
            for i, arm in enumerate(("R", "B1", "Q", "F"))
        ]
        native = self._run_projection_trials(g4a_plan, plan)
        spans = native["projection_probe"]["stages"]
        self.assertEqual(set(spans), {"D", "H"})
        embedded = torch.sin(self.ids[:, None].float() + torch.arange(CFG.hidden)).bfloat16()
        self.assertEqual(spans["D"]["qkv_in"], fingerprint(embedded[2:6]))
        self.assertEqual(spans["H"]["qkv_in"], fingerprint(embedded[6:]))
        for side in spans.values():
            self.assertEqual(
                set(side), {"qkv_in", "qkv_out", "o_in", "o_out", "mlp_in", "mlp_out", "next_qkv_in", "next_qkv_out"}
            )
            for digest_value in side.values():
                self.assertEqual(len(bytes.fromhex(digest_value)), 32)
        for t in self.sequence:
            folder = trial_dir(self.folder, t)
            worker = self.mod.read(folder, "worker")
            arm = t["append_arm"]
            self.assertEqual(worker["append_arm"], arm)
            self.assertEqual(worker["g4"]["append_state"], native["g4"]["append_state"])
            full = arm in ("B1", "F")
            self.assertEqual(worker["g4"]["o_rows"], [10 if full else 6] * CFG.layers)
            self.assertEqual(worker["g4"]["mlp_rows"], [[10] if full else [4, 2]] * CFG.layers)
            probe = worker["projection_probe"]
            self.assertEqual(probe["arm"], arm)
            if arm == "B1":
                self.assertEqual(probe["side"], "B1")
                self.assertEqual(probe["padded"], {})
                self.assertFalse((folder / "helper.json").exists())
                continue
            self.assertEqual(probe["side"], "D")
            self.assertEqual(probe["stages"], {"D": spans["D"]})
            self.assertEqual(probe["padded"], {} if arm == "R" else {"qkv": [10, 0, 6, CFG.layers]})
            helper = self.mod.read(folder, "helper")["projection_probe"]
            self.assertEqual((helper["side"], helper["arm"]), ("H", arm))
            self.assertEqual(helper["stages"], {"H": spans["H"]})
            modules = {"R": (), "Q": ("qkv",), "F": ("qkv", "o", "mlp")}[arm]
            self.assertEqual(helper["padded"], {name: [10, 6, 4, CFG.layers] for name in modules})

    def _run_g4b(self):
        plan = dict(**self.plan, g3=True, g4b=True, accuracy_only=True, nonce="tiny", pairs=2)
        trial = dict(
            cell=0, background=2, suffix=8, phase="trace", accuracy_only=True, g4_candidate="OM", search_index=0
        )
        self.sequence = [
            dict(trial, index=i, pair=i // 3 + 1, mode="B1" if arm == "B1" else "C", append_arm=arm)
            for i, arm in enumerate(("F", "B1", "L", "L", "B1", "F"))
        ]
        return self._run_projection_trials(g4b_plan, plan)

    def test_g4b_search_once_then_apply_local_heights_on_both_ranks(self):
        native = self._run_g4b()
        spans = native["projection_probe"]["stages"]
        self.assertEqual(set(spans), {"D", "H"})
        for t in self.sequence:
            folder = trial_dir(self.folder, t)
            w = self.mod.read(folder, "worker")
            arm = t["append_arm"]
            self.assertEqual(w["append_arm"], arm)
            self.assertEqual(w["g4"]["append_state"], native["g4"]["append_state"])
            d_rows = 6 if arm == "L" else 10
            self.assertEqual(w["g4"]["o_rows"], [d_rows] * CFG.layers)
            self.assertEqual(w["g4"]["mlp_rows"], [[d_rows]] * CFG.layers)
            probe = w["projection_probe"]
            if arm == "B1":
                self.assertEqual(probe, dict(side="B1", arm="B1", stages=spans, padded={}))
                self.assertFalse((folder / "helper.json").exists())
                continue
            helper = self.mod.read(folder, "helper")["projection_probe"]
            self.assertEqual(probe["padded"], {"qkv": [d_rows, 0, 6, CFG.layers]})
            h_shape = [4, 0, 4, CFG.layers] if arm == "L" else [10, 6, 4, CFG.layers]
            self.assertEqual(helper["padded"], dict.fromkeys(("qkv", "o", "mlp"), h_shape))
            for side, record in (("D", probe), ("H", helper)):
                self.assertEqual((record["side"], record["arm"]), (side, arm))
                self.assertEqual(record["stages"], {side: spans[side]})
                if t["index"] == 0:
                    # Identity projections are exact at every height, including the local minimum.
                    self.assertEqual(set(record["search"]), {"qkv", "o", "mlp"})
                    for failures in record["search"].values():
                        self.assertEqual(failures, [None] * len(g4b_plan.candidates(side, 2, 8)))
                else:
                    self.assertNotIn("search", record)

    def test_g4b_only_helper_qkv_needs_extra_rows(self):
        # A late mismatch at H's shortest height should change only H's QKV choice for both L runs.
        qkv = self.helper.model_runner.get_model().model.layers[1].self_attn.qkv_proj
        seen = []

        def sensitive(x):
            seen.append(len(x))
            return x + 1 if len(x) == 4 else x

        with patch.object(qkv, "forward", sensitive):
            native = self._run_g4b()
        first = self.mod.read(trial_dir(self.folder, self.sequence[0]), "helper")["projection_probe"]
        self.assertEqual(first["search"]["qkv"][0], 1)
        self.assertEqual(seen[-3:], [6, 6, 10])
        for t in self.sequence[2:4]:
            folder = trial_dir(self.folder, t)
            helper = self.mod.read(folder, "helper")["projection_probe"]
            self.assertEqual(helper["padded"]["qkv"], [6, 0, 4, CFG.layers])
            for name in ("o", "mlp"):
                self.assertEqual(helper["padded"][name], [4, 0, 4, CFG.layers])
            worker = self.mod.read(folder, "worker")
            self.assertEqual(worker["projection_probe"]["padded"]["qkv"], [6, 0, 6, CFG.layers])
            self.assertEqual(worker["g4"]["append_state"], native["g4"]["append_state"])

    def test_g4c_stream_must_match_before_admission(self):
        plan = dict(**self.plan, g4c_stream=1)
        for stream in (2, True, 1.0, None):
            self.mod.save(self.folder / "armed.json", dict(plan, g4c_stream=stream))
            with self.subTest(stream=stream), self.assertRaisesRegex(ValueError, "[Aa]rmed"):
                self.worker._forward_mixed(None, None, self.folder, plan, trace=True, extra={})

    def test_g4g_native_repeat_and_frozen_e_share_one_link(self):
        plan = dict(**self.plan, g3=True, g4g=True, nonce="tiny")
        base = dict(cell=0, pair=1, background=2, suffix=8, phase="timing", accuracy_only=False, g4c_stream=2)
        self.sequence = [
            dict(
                base,
                index=i,
                mode="C" if label == "E" else "B1",
                append_arm="E" if label == "E" else "B1",
                g4f_arm=label,
                g4_candidate="OM",
            )
            for i, label in enumerate(("R", "E", "B1"))
        ]
        with (
            patch.object(g4c_plan, "ROWS", {(8, 2): ((8, 6, 8), (6, 8, 10))}),
            patch("g4e_mlp.MLPProbe._scan", side_effect=AssertionError("Unexpected MLP replay")),
        ):
            self._run_projection_trials(g4g_plan, plan)
        for trial in self.sequence:
            folder = trial_dir(self.folder, trial)
            record = self.mod.read(folder, "worker")
            self.assertEqual(record["g4f_arm"], trial["g4f_arm"])
            if trial["mode"] == "B1":
                self.assertNotIn("projection_probe", record)
                self.assertFalse((folder / "helper.json").exists())
                continue
            for side, gate, down in (("worker", 8, 6), ("helper", 10, 4)):
                mlp = self.mod.read(folder, side)["projection_probe"]["mlp_probe"]
                self.assertEqual(mlp["counts"], {"gate_up": [[gate]] * CFG.layers, "down": [[down]] * CFG.layers})

    def test_g4h_forced_split_and_live_routing_share_one_link(self):
        import g4h_plan
        import g4h_runtime

        plan = dict(**self.plan, g3=True, g4h=True, nonce="tiny")
        base = dict(cell=0, pair=1, background=2, phase="timing", accuracy_only=False, g4c_stream=1, g4_candidate="OM")
        arms = (("E", 8), ("A", 4), ("A", 8), ("A", 4), ("R", 8))
        self.sequence = [
            dict(
                base,
                index=i,
                mode="B1" if label == "R" else "AUTO",
                append_arm={"E": "E", "A": "AUTO", "R": "B1"}[label],
                g4f_arm=label,
                suffix=size,
            )
            for i, (label, size) in enumerate(arms)
        ]
        self.auto_routes = {0: "C", 1: "B1", 2: "C", 3: "B1"}
        self.d.wire = g3_plan.suite_wire(CFG, self.sequence)
        self.h.wire = self.d.wire.copy()
        decide = g4h_runtime.decide

        def tiny_decide(label, *, prefix, suffix, decodes, block, ready):
            route = decide(label, prefix=8192, suffix=512 * suffix, decodes=8, block=128, ready=ready)
            return dict(route, prefix=prefix, suffix=suffix, decodes=decodes, block=block)

        with (
            patch.object(g4c_plan, "ROWS", {(8, 2): ((8, 6, 8), (6, 8, 10))}),
            patch.object(g4h_runtime, "decide", side_effect=tiny_decide),
        ):
            self._run_projection_trials(g4h_plan, plan)
        for t in self.sequence:
            folder = trial_dir(self.folder, t)
            record = self.mod.read(folder, "worker")
            split = self.auto_routes.get(t["index"]) == "C"
            self.assertEqual((folder / "helper.json").exists(), split)
            self.assertEqual((folder / "accepted.json").exists(), split)
            self.assertEqual(record["append_arm"], "E" if split else "B1")
            self.assertEqual(record["g4f_arm"], t["g4f_arm"])
            self.assertEqual("decision" in record, t["mode"] == "AUTO")

    def test_g4c_frozen_heights_without_capture_in_warmup_or_timing(self):
        from g4a_probe import AppendProbe
        from g4r_probe import RecheckProbe

        trial = self._trial

        def checked_trial(t):
            if t["phase"] == "trace":
                return trial(t)
            with (
                patch.object(AppendProbe, "_watch", side_effect=AssertionError("Unexpected append capture")),
                patch.object(RecheckProbe, "_repeat", side_effect=AssertionError("Unexpected native replay")),
                patch.object(RecheckProbe, "_capture", side_effect=AssertionError("Unexpected decode capture")),
            ):
                trial(t)

        plan = dict(
            **self.plan,
            g3=True,
            g4c=True,
            nonce="tiny",
            lengths=list(g4c_plan.LENGTHS),
            backgrounds=list(g4c_plan.BACKGROUNDS),
            pairs=g4c_plan.PAIRS,
        )
        with (
            patch.object(g4c_plan, "SHAPES", ((8, 2),)),
            patch.object(g4c_plan, "ROWS", {(8, 2): ((8, 6, 8), (6, 8, 10))}),
            patch.object(g4c_plan, "ROUNDS", (("trace", 1), ("warmup", 0), ("timing", 1), ("timing", 2), ("trace", 2))),
            patch("g4b_probe.Search", side_effect=AssertionError("Unexpected geometry search")),
            patch.object(self, "_trial", checked_trial),
        ):
            plan["frozen_rows"] = g4c_plan.layouts()
            self.sequence = g4c_plan.trials(plan)
            native = self._run_projection_trials(g4c_plan, plan)
        spans = native["projection_probe"]["stages"]
        for t in self.sequence:
            folder = trial_dir(self.folder, t)
            w = self.mod.read(folder, "worker")
            trace = t["phase"] == "trace"
            split = t["append_arm"] == "L"
            self.assertIs(w["accuracy_only"], trace)
            self.assertNotIn("search_index", w)
            self.assertEqual(w["g4"]["o_rows"], [6 if split else 10] * CFG.layers)
            self.assertEqual(w["g4"]["mlp_rows"], [[8 if split else 10]] * CFG.layers)
            if trace:
                self.assertEqual(w["g4"]["append_state"], native["g4"]["append_state"])
            else:
                self.assertEqual(set(w["g4"]), {"order", "o_rows", "mlp_rows"})
            if not split:
                self.assertNotIn("row_plan", w)
                self.assertFalse((folder / "helper.json").exists())
                if trace:
                    self.assertEqual(w["projection_probe"], native["projection_probe"])
                else:
                    self.assertNotIn("projection_probe", w)
                continue
            self.assertEqual(w["row_plan"], dict(qkv=[8, 0], o=[6, 0], mlp=[8, 0]))
            helper = self.mod.read(folder, "helper")
            d_rows = dict(qkv=[8, 0, 6, CFG.layers])
            h_rows = dict(qkv=[6, 0, 4, CFG.layers], o=[8, 0, 4, CFG.layers], mlp=[10, 6, 4, CFG.layers])
            for side, record, padded in (("D", w, d_rows), ("H", helper, h_rows)):
                expected = dict(side=side, arm="L", padded=padded)
                if trace:
                    expected["stages"] = {side: spans[side]}
                self.assertEqual(record["projection_probe"], expected)

    def test_g4d_numeric_evidence_and_unpadded_rows_on_each_rank(self):
        import g4d_plan
        from g4d_numeric import compare

        plan = dict(
            **self.plan,
            g3=True,
            g4d=True,
            accuracy_only=True,
            nonce="tiny",
            lengths=list(g4d_plan.LENGTHS),
            backgrounds=list(g4d_plan.BACKGROUNDS),
            pairs=g4d_plan.GROUPS,
        )
        with (
            patch.object(g4d_plan, "SHAPES", ((8, 2),)),
            patch.object(g4c_plan, "SHAPES", ((8, 2),)),
            patch.object(g4c_plan, "ROWS", {(8, 2): ((8, 10, 8), (6, 8, 10))}),
            patch("g4b_probe.Search", side_effect=AssertionError("Unexpected geometry search")),
        ):
            plan["frozen_rows"] = g4c_plan.layouts()
            self.sequence = g4d_plan.trials(plan)
            native = self._run_projection_trials(g4d_plan, plan)
        self.assertCountEqual([t["append_arm"] for t in self.sequence], ["B1", "L", "H0", "U"] * 4)
        store = self.folder / "g4d-values"
        self.assertEqual(native["append_arm"], "B1")
        logits = (store / (native["append_logits_sha256"] + ".bin")).read_bytes()
        self.assertEqual(logits, (2 * self.expected[-1].float()).numpy().tobytes())
        # The last two logical pages are reversed in the physical cache.
        state = native["g4"]["append_state"]
        self.assertEqual(state["h_v"][1], fingerprint(self.pools[1][1, [11, 10]]))
        self.assertEqual(state["last_hidden"], fingerprint(self.expected[-1]))
        for t in self.sequence:
            folder = trial_dir(self.folder, t)
            worker = self.mod.read(folder, "worker")
            arm = t["append_arm"]
            self.assertEqual(worker["append_arm"], arm)
            result = compare(
                store, native, worker, layers=CFG.layers, heads=CFG.kv_heads, dim=CFG.dim, hidden=CFG.hidden
            )
            self.assertEqual((result["d_kv_changed"], result["h_kv_changed"]), (0, 0))
            self.assertEqual(result["logits"]["different_values"], 0)
            self.assertEqual(result["hidden"]["different_values"], 0)
            if arm == "B1":
                self.assertFalse((folder / "helper.json").exists())
                continue
            # H0 removes only the helper's padding. U also shortens D's local mixed projections.
            qkv, o, mlp = (6, 6, 6) if arm == "U" else (8, 10, 8)
            self.assertEqual(worker["projection_probe"]["padded"], {"qkv": [qkv, 0, 6, CFG.layers]})
            self.assertEqual(worker["g4"]["o_rows"], [o] * CFG.layers)
            self.assertEqual(worker["g4"]["mlp_rows"], [[mlp]] * CFG.layers)
            h_rows = dict(qkv=[6, 0, 4, CFG.layers], o=[8, 0, 4, CFG.layers], mlp=[10, 6, 4, CFG.layers])
            if arm in ("H0", "U"):
                h_rows = dict.fromkeys(("qkv", "o", "mlp"), [4, 0, 4, CFG.layers])
            helper = self.mod.read(folder, "helper")
            self.assertEqual(helper["projection_probe"]["padded"], h_rows)
            self.assertEqual(helper["projection_probe"]["arm"], arm)

    def test_g4e_selects_independent_mlp_blocks_on_both_ranks(self):
        import g4e_plan
        from g4d_numeric import compare

        plan = dict(
            **self.plan,
            g3=True,
            g4e=True,
            accuracy_only=True,
            nonce="tiny",
            lengths=list(g4e_plan.LENGTHS),
            backgrounds=list(g4e_plan.BACKGROUNDS),
            pairs=g4e_plan.GROUPS,
        )
        seen = {}

        def attach(model, make_mlp):
            # Only the second layer dislikes its unsplit local height. Make D and H fail different projections.
            TestG22Worker._attach_projections(model, make_mlp)
            mlp = model.model.layers[1].mlp
            side = "D" if model is self.model else "H"
            if side == "D":
                mlp.gate_up_proj.forward = lambda x: x + 1 if len(x) == 6 else x
            else:
                mlp.down_proj.forward = lambda x: x + 1 if len(x) == 4 else x

            def watch(_module, args, _result, op):
                if (self.folder / "warm_helper.json").exists() and self.worker._trial["mode"] == "C":
                    seen[side, op].append(len(args[0]))

            for op in g4e_plan.OPS:
                seen[side, op] = []
                hook = getattr(mlp, op + "_proj").register_forward_hook(partial(watch, op=op))
                self.stack.callback(hook.remove)

        with (
            patch.object(g4e_plan, "SHAPES", ((8, 2),)),
            patch.object(g4c_plan, "SHAPES", ((8, 2),)),
            patch.object(g4c_plan, "ROWS", {(8, 2): ((8, 10, 8), (6, 8, 10))}),
            patch.object(self, "_attach_projections", attach),
        ):
            plan["frozen_rows"] = g4c_plan.layouts()
            self.sequence = g4e_plan.trials(plan)
            native = self._run_projection_trials(g4e_plan, plan)
        choices = {
            "D": dict(gate_up=[[4, 4, 0], [2, 2, 0]], down=[[6, 6, 0]]),
            "H": dict(gate_up=[[4, 4, 0]], down=[[2, 2, 0], [2, 2, 0]]),
        }
        self.assertCountEqual([t["append_arm"] for t in self.sequence], ["B1", "L", "E"] * 4)
        for t in self.sequence:
            folder = trial_dir(self.folder, t)
            worker = self.mod.read(folder, "worker")
            arm = t["append_arm"]
            result = compare(
                self.folder / "g4d-values",
                native,
                worker,
                layers=CFG.layers,
                heads=CFG.kv_heads,
                dim=CFG.dim,
                hidden=CFG.hidden,
            )
            self.assertEqual((result["d_kv_changed"], result["h_kv_changed"]), (0, 0))
            self.assertEqual(result["logits"]["different_values"], 0)
            self.assertEqual(result["hidden"]["different_values"], 0)
            if arm == "B1":
                self.assertFalse((folder / "helper.json").exists())
                continue
            self.assertEqual(worker["g4"]["mlp_rows"], [[8 if arm == "L" else 6]] * CFG.layers)
            for side, record, height in (("D", worker, 8), ("H", self.mod.read(folder, "helper"), 10)):
                probe = record["projection_probe"]
                self.assertEqual(probe["stages"][side], native["projection_probe"]["stages"][side])
                if t["index"] == 0:
                    scan = probe["mlp_probe"]
                    for op in g4e_plan.OPS:
                        self.assertEqual(scan["counts"][op], [[height]] * CFG.layers)
                        bad = scan["first_bad"][op]
                        self.assertEqual(bad[0], 1 if len(choices[side][op]) == 2 else None)
                        self.assertIsNone(bad[-1])
                elif arm == "E":
                    execution = probe["mlp_probe"]
                    self.assertEqual(execution["selected"], choices[side])
                    for op, blocks in choices[side].items():
                        self.assertEqual(execution["counts"][op], [[b[1] for b in blocks]] * CFG.layers)
                else:
                    self.assertNotIn("mlp_probe", probe)
        # Neither same-input replays nor the two physical blocks should fire extra live module hooks.
        for (side, _), calls in seen.items():
            heights = {"D": {"L": 8, "E": 6}, "H": {"L": 10, "E": 4}}[side]
            self.assertEqual(calls, [heights[t["append_arm"]] for t in self.sequence if t["mode"] == "C"])

    def test_g4f_timing_uses_frozen_projections_and_an_independent_native_repeat(self):
        import g4f_plan

        # Tiny D exercises a two-block gate and tiny H the original nonzero L offset.
        choices = {
            "D": dict(gate_up=[[4, 4, 0], [2, 2, 0]], down=[[6, 6, 0]]),
            "H": dict(gate_up=[[4, 10, 6]], down=[[4, 4, 0]]),
        }
        plan = dict(
            **self.plan,
            g3=True,
            g4f=True,
            nonce="tiny",
            lengths=list(g4f_plan.LENGTHS),
            backgrounds=list(g4f_plan.BACKGROUNDS),
            pairs=2,
        )
        with (
            patch.object(g4f_plan, "PAIRS", 2),
            patch.object(g4f_plan, "SHAPES", ((8, 2),)),
            patch.object(g4c_plan, "SHAPES", ((8, 2),)),
            patch.object(g4c_plan, "ROWS", {(8, 2): ((8, 10, 8), (6, 8, 10))}),
            patch.object(g4f_plan, "selected", side_effect=lambda side, n, suffix: choices[side]),
            patch("g4b_probe.Search", side_effect=AssertionError("Unexpected projection search")),
            patch("g4e_mlp.MLPProbe._scan", side_effect=AssertionError("Unexpected MLP scan")),
            patch("g4a_probe.AppendProbe._watch", side_effect=AssertionError("Unexpected append capture")),
            patch("g4r_probe.RecheckProbe._capture", side_effect=AssertionError("Unexpected decode capture")),
            patch("g4r_probe.RecheckProbe._repeat", side_effect=AssertionError("Unexpected native replay")),
        ):
            plan.update(frozen_rows=g4c_plan.layouts(), e_layouts=g4f_plan.layouts())
            self.sequence = g4f_plan.trials(plan)
            self._run_projection_trials(g4f_plan, plan)
        self.assertCountEqual([t["g4f_arm"] for t in self.sequence], ["B1", "R", "L", "H0", "U", "E"] * 3)
        self.assertFalse((self.folder / "g4d-values").exists())
        for t in self.sequence:
            folder = trial_dir(self.folder, t)
            worker = self.mod.read(folder, "worker")
            label = t["g4f_arm"]
            self.assertTrue(worker["g4f"])
            self.assertEqual(worker["g4f_arm"], label)
            self.assertFalse(worker["accuracy_only"])
            self.assertNotIn("append_logits_sha256", worker)
            self.assertEqual(set(worker["g4"]), {"order", "o_rows", "mlp_rows"})
            if label in ("B1", "R"):
                self.assertEqual((worker["append_arm"], worker["mode"]), ("B1", "B1"))
                self.assertNotIn("row_plan", worker)
                self.assertNotIn("projection_probe", worker)
                self.assertFalse((folder / "helper.json").exists())
                continue
            qkv, o = (6, 6) if label == "U" else (8, 10)
            mlp = 6 if label in ("U", "E") else 8
            self.assertEqual(worker["row_plan"], dict(qkv=[qkv, 0], o=[o, 0], mlp=[mlp, 0]))
            self.assertEqual(worker["g4"]["o_rows"], [o] * CFG.layers)
            self.assertEqual(worker["g4"]["mlp_rows"], [[mlp]] * CFG.layers)
            h_rows = dict(qkv=[6, 0, 4, CFG.layers], o=[8, 0, 4, CFG.layers], mlp=[10, 6, 4, CFG.layers])
            if label in ("H0", "U"):
                h_rows = dict.fromkeys(h_rows, [4, 0, 4, CFG.layers])
            elif label == "E":
                h_rows["mlp"] = [4, 0, 4, CFG.layers]
            d_rows = dict(qkv=[qkv, 0, 6, CFG.layers])
            helper = self.mod.read(folder, "helper")
            for side, record, padded in (("D", worker, d_rows), ("H", helper, h_rows)):
                expected = dict(side=side, arm=label, padded=padded)
                if label == "E":
                    counts = {op: [[b[1] for b in blocks]] * CFG.layers for op, blocks in choices[side].items()}
                    expected["mlp_probe"] = dict(counts=counts, selected=choices[side])
                self.assertEqual(record["projection_probe"], expected)

    def test_g4f_rejects_mislabeled_repeat_and_instrumented_trials(self):
        from g4f_probe import timing_fields

        trial = dict(phase="timing", accuracy_only=False, g4f_arm="R", append_arm="B1", g4_candidate="OM", mode="B1")
        self.assertEqual(timing_fields(trial), dict(g4f=True, g4f_arm="R", accuracy_only=False))
        for tamper in (
            dict(mode="C"),
            dict(append_arm="E"),
            dict(scan_index=0),
            dict(accuracy_only=True),
            dict(phase="trace"),
        ):
            with self.subTest(tamper=tamper), self.assertRaisesRegex(ValueError, "G4F timing"):
                timing_fields(dict(trial, **tamper))

    def test_g4_repeated_dynamic_splits_and_native_skips_share_one_prefix(self):
        from test_g4 import good_row

        plan = dict(**self.plan, g3=True, g4=True, nonce="tiny")
        self.mod.save(self.folder / "g22.json", plan)
        self.sequence = [
            dict(
                index=i,
                cell=0,
                mode="AUTO" if i else "C",
                background=2,
                pair=1,
                suffix=size,
                phase="validation" if i else "calibration",
            )
            for i, size in enumerate((8, 4, 8, 4, 8, 4))
        ]
        self.auto_routes = {1: "B1", 2: "C", 3: "B1", 4: "C", 5: "B1"}
        self.d.wire = g3_plan.suite_wire(CFG, self.sequence)
        self.h.wire = self.d.wire.copy()
        self._instrument(IdentityMLP)
        prime = self._prime

        def setup(index):
            prime(index)
            if index == 0:
                self.mod.save(
                    self.folder / "profile.json",
                    dict(
                        nonce="tiny",
                        model="tiny",
                        prefix_sha256=self.worker._signature,
                        table={"8/8/2": good_row()},
                    ),
                )

        with patch.object(g4_plan, "trials", return_value=self.sequence), patch.object(self, "_prime", setup):
            self._run()
        for t in self.sequence[1:]:
            folder = trial_dir(self.folder, t)
            split = t["suffix"] == 8
            self.assertEqual((folder / "accepted.json").exists(), split)
            self.assertEqual((folder / "helper.json").exists(), split)
            record = self.mod.read(folder, "worker")
            self.assertEqual(record["g4"]["mlp_rows"], ([[4, 2]] if split else [[6]]) * CFG.layers)

    def _accuracy_run(self, plan, module, version, make_mlp):
        # Scale one complete group down to two decodes and eight append tokens.
        calibrations = [t for t in module.trials(plan) if not t["pair"]]
        self.sequence = [dict(t, suffix=8, background=2, index=i) for i, t in enumerate(calibrations)]
        self.mod.save(self.folder / "g22.json", plan)
        self._instrument(make_mlp)
        cache = self.layers[0].kv_cache
        history = fingerprint(cache[:, [1, 4]].flatten(1, 2)[:, :3])
        with patch.object(module, "trials", return_value=self.sequence):
            self._run()
        for t in self.sequence:
            record = self.mod.read(trial_dir(self.folder, t), "worker")
            trace = record[version]
            self.assertEqual(record["counts"], [10 if t["mode"] == "B1" else 6] * CFG.layers)
            if t.get("phase") != "timing":
                self.assertEqual(trace["layers"][0]["history"][1], history)
                self.assertEqual(trace["layers"][0]["written"][1], fingerprint(cache[:, 4, 1]))
            yield t, trace
        for block in self.model.model.layers:
            self.assertNotIn("forward", vars(block.self_attn.o_proj))
            self.assertNotIn("forward", vars(block.mlp))
            self.assertFalse(block.self_attn.qkv_proj._forward_hooks)
