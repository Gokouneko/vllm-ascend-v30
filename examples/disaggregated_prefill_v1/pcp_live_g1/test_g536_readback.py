# SPDX-License-Identifier: Apache-2.0
"""Exercise low-memory G5.36 owner writes and delayed readback with the CPU MoE fixture."""

import importlib
import json
import weakref
from types import SimpleNamespace as NS

import torch
from test_g2_worker import WorkerFixture
from test_g535_worker import MOE_CFG, Qwen3MoeForCausalLM


class TestG536Readback(WorkerFixture):
    def setUp(self):
        super().setUp()
        self.g5 = importlib.import_module("g5_worker")
        self.moe = Qwen3MoeForCausalLM()
        self.reuse = NS(req_id="reuse", num_computed_tokens=MOE_CFG.end, prompt_token_ids=self.prompt + [1, 2])

    def make_step(self, check, *, legacy=False):
        req, peers = self.mod.admit(self.output, self.armed, MOE_CFG)
        cls = self.g5._MoeAppend if legacy else self.g5._LowMemoryMoeAppend
        armed = dict(self.armed, mode="B1" if check == "native" else "C")
        step = cls(self.folder, self.moe, armed, req, {}, MOE_CFG)
        step.prepare(peers, self.layout.pages[:4], None)
        step.pages = self.layout.pages
        step.sampled = True
        step.record.update(width=4, shard=2, committed=True, g512=dict(check=check))
        if not step.split:
            return step
        forward = step.make_forward(self.layout)
        # Observe the joined K/V backing allocations, not just the short-lived suffix views.
        if not legacy:
            references = []
            accept = forward.written.append

            def observe(pair):
                references.extend(weakref.ref(x._base) for x in pair)
                accept(pair)

            forward.written.append = observe
        for index, layer in enumerate(step.layers):
            source = torch.randn((2, 10, 4, 128), dtype=torch.bfloat16)
            local = source[:, :4].unbind()
            shards = source[:, 2:].chunk(4, dim=1)
            forward._cache(index, layer, local, shards)
            actual = layer.kv_cache.flatten(1, 2)[:, self.layout.slots.long()]
            self.assertTrue(torch.equal(actual, source))
            if not legacy:
                self.assertTrue(all(ref() is None for ref in references[-2:]))
        if not legacy:
            del forward.written.append
        step.written = forward.written
        return step

    def test_timing_discards_and_audit_reads_all_48_layers(self):
        for check, storage, count in (("no_readback", "none", 0), ("batched", "cpu", 96)):
            with self.subTest(check=check):
                step = self.make_step(check)
                self.assertEqual(step.written.count, 48)
                self.assertEqual(len(step.written.pairs), count // 2)
                self.assertTrue(all(x.device.type == "cpu" for pair in step.written.pairs for x in pair))
                step.verify_reuse(self.reuse, MOE_CFG.block)
                self.assertIsNone(step.written)
                record = json.loads((self.folder / "worker.json").read_text())
                self.assertEqual(record["kv_checked"], storage == "cpu")
                self.assertEqual(record["reuse_hit"], MOE_CFG.end)
                audit = record["g512"]
                self.assertEqual(audit["reference_storage"], storage)
                self.assertEqual((audit["retained_tensors"], audit["checked_tensors"]), (count, count))
                self.assertLessEqual(audit["check_start_ns"], audit["release_start_ns"])
                self.assertLessEqual(audit["release_start_ns"], audit["check_end_ns"])

    def test_native_and_legacy_unchanged(self):
        for check, retained in (("native", 0), ("no_readback", 96), ("batched", 96)):
            with self.subTest(check=check):
                step = self.make_step(check, legacy=True)
                step.verify_reuse(self.reuse, MOE_CFG.block)
                audit = step.record["g512"]
                self.assertNotIn("reference_storage", audit)
                self.assertEqual(audit["retained_tensors"], retained)

    def test_mismatches_are_detected_at_reuse(self):
        for fault in ("last_value", "first_key", "shape", "dtype"):
            with self.subTest(fault=fault):
                step = self.make_step("batched")
                if fault == "last_value":
                    step.layers[-1].kv_cache[1, 10, -1, -1, -1] = 123
                elif fault == "first_key":
                    step.layers[0].kv_cache[0, 8, 0, 0, 0] = 123
                else:
                    k, v = step.written.pairs[-1]
                    step.written.pairs[-1] = (k, v[:1] if fault == "shape" else v.float())
                with self.assertRaisesRegex(RuntimeError, "KV readback"):
                    step.verify_reuse(self.reuse, MOE_CFG.block)
                self.assertFalse(step.record["kv_checked"])
                self.assertNotIn("checked_tensors", step.record["g512"])

    def test_incomplete_writes_and_policy_switch_rejected(self):
        step = self.make_step("no_readback")
        step.written.count -= 1
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            step.check_commit()
        step = self.make_step("batched")
        step.record["g512"]["check"] = "no_readback"
        with self.assertRaisesRegex(ValueError, "changed readback"):
            step.check_commit()
