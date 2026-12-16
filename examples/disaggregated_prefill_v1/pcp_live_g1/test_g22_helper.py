# SPDX-License-Identifier: Apache-2.0
"""One resident H serves distinct C requests interleaved with native B trials on CPU."""

from __future__ import annotations

import hashlib
import json
import sys
import tempfile
import unittest
from contextlib import ExitStack, nullcontext
from pathlib import Path
from queue import Queue
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import g1_split
import g22_helper
import torch
from g1_verify import digest
from g22_plan import protocol, trial_dir, trials
from test_g1_split import L, Qwen3ForCausalLM, Wire, cpu_fia


class TestResidentHelper(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        self.root = root = Path(stack.enter_context(tempfile.TemporaryDirectory()))
        stack.enter_context(patch.object(Path, "cwd", return_value=root))
        stack.enter_context(patch.object(g1_split, "G1", L))
        self.fia = Mock(side_effect=cpu_fia)
        mocks = {
            "torch_npu": NS(npu_fused_infer_attention_score=self.fia),
            "vllm.config": NS(set_current_vllm_config=lambda *_: nullcontext()),
            "vllm.forward_context": NS(set_forward_context=lambda *a, **kw: nullcontext()),
            "vllm_ascend.worker.worker": NS(NPUWorker=object),
            "vllm_ascend.ops.rotary_embedding": NS(update_cos_sin=lambda p: None),
            "vllm_ascend.attention.attention_mask": NS(
                AttentionMaskBuilder=lambda dev: NS(get_splitfuse_attn_mask=lambda: None)
            ),
        }
        stack.enter_context(patch.dict(sys.modules, mocks))
        import g1_helper

        model = Qwen3ForCausalLM()
        self.worker = g1_helper.G1HelperWorker()
        self.worker.model_runner = NS(get_model=lambda: model)
        self.worker.vllm_config = NS()
        stack.enter_context(patch.object(g1_helper, "worker_state", return_value=dict(pid=123, helper_model=True)))
        queues = [Queue(), Queue()]
        d, self.h = (Wire(rank, queues) for rank in (0, 1))
        self.link = stack.enter_context(patch.object(g22_helper, "link", return_value=nullcontext(self.h)))
        self.prefixes = []
        checksum = hashlib.sha256()
        for i in range(L.layers):
            prefix = torch.full(L.shape(L.prefix), float(i + 1), dtype=torch.bfloat16)
            d(0, prefix.shape, prefix)
            self.prefixes.append(prefix)
            checksum.update(prefix.view(torch.int16).numpy())
        self.signature = checksum.hexdigest()
        (root / "g22.json").write_text(json.dumps(dict(pairs=2)))
        (root / "release.json").write_text(json.dumps(dict(request="prime", reuse_request="last")))
        for trial in trials(2):
            if trial["mode"] != "C":
                continue
            folder = trial_dir(root, trial)
            folder.mkdir(parents=True)
            i = trial["index"]
            ids = torch.arange(L.half) + i
            g1_helper.save(
                folder / "entry.json",
                dict(
                    trial_index=i,
                    mode="C",
                    request=f"append-{i}",
                    prefix_sha256=self.signature,
                    prompt_sha256=digest([0] * L.middle + ids.tolist()),
                    suffix_ids_sha256=digest(ids.tolist()),
                ),
            )
            d(0, (L.half,), ids)
            for _ in range(L.layers):
                d(0, L.shape(L.half), torch.full(L.shape(L.half), i + 10, dtype=torch.bfloat16))

    def serve(self):
        return self.worker.g1_forward(dict(g22=True, g2_warm=True, request="prime"), 29587)

    def test_one_prefix_distinct_suffixes_and_incremental_evidence(self):
        final = self.serve()
        self.link.assert_called_once_with(1, 29587, protocol(L, 2))
        warm = json.loads((self.root / "warm_helper.json").read_text())
        self.assertEqual(warm["rehearsal_counts"], [L.half] * L.layers)
        self.assertEqual(warm["prefix_sha256"], self.signature)
        self.assertEqual(warm["calls"], L.layers + 1)
        self.assertEqual(final["release_request"], "last")
        self.assertEqual(final["prefix_sha256"], self.signature)
        self.assertLessEqual(final["teardown_start_ns"], final["teardown_end_ns"])
        totals = {k: warm[k] for k in ("calls", "tx_bytes", "rx_bytes")}
        split = 0
        for trial in trials(2):
            path = trial_dir(self.root, trial) / "helper.json"
            if trial["mode"] == "B1":
                self.assertFalse(path.exists())
                continue
            split += 1
            info = json.loads(path.read_text())
            self.assertEqual(info["trial_index"], trial["index"])
            self.assertEqual(info["prefix_sha256"], self.signature)
            self.assertEqual(info["counts"], [L.half] * L.layers)
            self.assertEqual(info["calls"], 2 * L.layers + 2)
            self.assertEqual(len(info["broadcasts"]["exchange_ms"]), info["calls"])
            for k in totals:
                totals[k] += info[k]
            for i in range(L.layers):
                args = self.fia.call_args_list[split * L.layers + i].kwargs
                kv = torch.stack((args["key"], args["value"])).reshape(L.shape(L.end))
                self.assertTrue(torch.equal(kv[:, : L.prefix], self.prefixes[i]))
                self.assertTrue((kv[:, L.prefix : L.middle] == trial["index"] + 10).all())
        self.assertEqual(self.fia.call_count, (1 + split) * L.layers)
        self.assertEqual(totals, {k: final[k] for k in totals})

    def test_bad_prefix_fails_before_hot_receive(self):
        path = trial_dir(self.root, trials(2)[0]) / "entry.json"
        path.write_text(json.dumps({**json.loads(path.read_text()), "prefix_sha256": "b" * 64}))
        with self.assertRaisesRegex(ValueError, "different prefix"):
            self.serve()
        self.assertEqual(self.h.calls, L.layers + 1)

    def test_repeated_request_fails_before_second_suffix(self):
        split = [t for t in trials(2) if t["mode"] == "C"]
        path = trial_dir(self.root, split[1]) / "entry.json"
        path.write_text(json.dumps({**json.loads(path.read_text()), "request": "append-0"}))
        with self.assertRaisesRegex(ValueError, "repeated request"):
            self.serve()
        self.assertEqual(self.h.calls, L.layers + 1 + 2 * L.layers + 2)

    def test_unrelated_release_cannot_complete_the_run(self):
        (self.root / "release.json").write_text(json.dumps(dict(request="other", reuse_request="last")))
        with self.assertRaisesRegex(ValueError, "Wrong G2.2 release"):
            self.serve()

    def test_abort_and_timeout(self):
        path = self.root / "unavailable.json"
        with self.assertRaises(TimeoutError):
            g22_helper._wait(self.root, path, 0)
        (self.root / "skipped.json").touch()
        with self.assertRaisesRegex(RuntimeError, "aborted"):
            self.serve()
        self.assertEqual(self.h.calls, L.layers + 1)
