# SPDX-License-Identifier: Apache-2.0
"""Check owner-side G5.3 observations with a permuted page table and a CPU sampler."""

import hashlib
import json
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch

import torch
from g53_probe import ReuseProbe, capture_mixed
from test_g2_layout import CFG, MixedLayoutFixture


class Model(torch.nn.Module):
    def forward(self, hidden):
        return hidden

    def compute_logits(self, hidden_states):
        return 2 * hidden_states.float()


class TestG53Probe(MixedLayoutFixture):
    def setUp(self):
        super().setUp()
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name) / "trial"
        self.folder.mkdir()
        self.receipt = self.folder / "g53-reuse.json"
        self.model = Model()
        self.step = NS(
            model=self.model,
            folder=self.folder,
            layout=CFG,
            layers=self.layers,
            pages=self.mixed().pages,
            n=2,
            record=dict(request="append", vocab_size=CFG.hidden),
        )
        for i, layer in enumerate(self.layers):
            layer.kv_cache.copy_(torch.arange(layer.kv_cache.numel()).reshape_as(layer.kv_cache) + i)
        self.md.num_actual_tokens = CFG.block
        self.md.actual_seq_lengths_q = [CFG.block]
        self.md.seq_lens_list = [CFG.end + CFG.block]
        self.md.block_tables = self.md.block_tables[-1:]
        self.md.block_tables[0, -1] = 2
        self.md.slot_mapping = torch.tensor([4, 5])
        context = NS(get_forward_context=lambda: NS(attn_metadata=self.metadata))
        modules = patch.dict(sys.modules, {"vllm.forward_context": context})
        modules.start()
        self.addCleanup(modules.stop)
        self.hidden = torch.arange(16, dtype=torch.bfloat16).reshape(2, CFG.hidden)

    def check_tensor(self, digest, tensor):
        data = (tensor.view(torch.int16) if tensor.dtype == torch.bfloat16 else tensor).numpy().tobytes()
        self.assertEqual(digest, hashlib.sha256(data).hexdigest())
        self.assertEqual((self.folder.parent / "g53-values" / f"{digest}.bin").read_bytes(), data)

    def test_mixed_rows(self):
        logits = torch.arange(24, dtype=torch.bfloat16).reshape(3, CFG.hidden)
        with self.assertRaisesRegex(ValueError, "mixed logits"):
            capture_mixed(self.step, logits[1:])
        capture_mixed(self.step, logits)
        hashes = self.step.record["g53_mixed_logits"]
        self.assertEqual(len(hashes), 3)
        for key, row in zip(hashes, logits):
            self.check_tensor(key, row.float())
        with self.assertRaisesRegex(ValueError, "duplicate"):
            capture_mixed(self.step, logits)

    def test_inline_and_delayed_sampler(self):
        for delayed in (False, True):
            with self.subTest(delayed=delayed):
                probe = ReuseProbe(self.step, "reuse")
                expected = [layer.kv_cache[:, [8, 9, 11, 10]].clone() for layer in self.layers]
                with probe.installed():
                    hidden = self.model(self.hidden)
                    for layer in self.layers:
                        layer.kv_cache.add_(1)
                    if not delayed:
                        result = self.model.compute_logits(hidden[-1:])
                if delayed:
                    self.assertFalse(probe.done)
                    self.assertFalse(self.receipt.exists())
                    with probe.installed():
                        result = self.model.compute_logits(hidden[-1:])
                self.assertTrue(probe.done)
                self.assertTrue(torch.equal(result, 2 * self.hidden[-1:].float()))
                self.assertNotIn("forward", vars(self.model))
                self.assertNotIn("compute_logits", vars(self.model))
                record = json.loads(self.receipt.read_text())
                self.assertEqual(set(record), {"request", "append_request", "pages_match", "k", "v", "logits"})
                self.assertEqual((record["request"], record["append_request"]), ("reuse", "append"))
                self.assertTrue(record["pages_match"])
                self.check_tensor(record["logits"], result[0])
                for index, name in enumerate(("k", "v")):
                    self.assertEqual(len(record[name]), CFG.layers)
                    for key, kv in zip(record[name], expected):
                        self.check_tensor(key, kv[index])
                self.receipt.unlink()

    def test_wrong_history_or_sampler_must_not_publish(self):
        self.md.block_tables[0, 4] = 3
        with self.assertRaisesRegex(ValueError, "history pages"), ReuseProbe(self.step, "reuse").installed():
            self.model(self.hidden)
        self.md.block_tables[0, 4] = 8
        with self.assertRaisesRegex(ValueError, "hidden row"), ReuseProbe(self.step, "reuse").installed():
            self.model.compute_logits(self.model(self.hidden)[:1])
        self.step.layers.pop()
        with self.assertRaisesRegex(ValueError, "layer list"), ReuseProbe(self.step, "reuse").installed():
            self.model(self.hidden)
        self.assertNotIn("forward", vars(self.model))
        self.assertNotIn("compute_logits", vars(self.model))
        self.assertFalse(self.receipt.exists())
