# SPDX-License-Identifier: Apache-2.0
"""Exercise the row-height intervention and replay a complete 16-stream G3.2 report on CPU."""

from __future__ import annotations

import json
import tempfile
import unittest
from functools import partial
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch

import g3_verify
import torch
from g1_verify import LAYERS, digest
from g22_plan import trial_dir
from g32_plan import FOCUS, trials
from g32_probe import DecodeProbe
from g32_verify import FIELDS, Audit, verify
from test_g2_layout import CFG
from test_g2_verify import save
from test_g3_sizes import capture_arm
from test_g3_verify import _close_link, _streaming_client
from test_g22_verify import make_trial, read


class TestProjection(unittest.TestCase):
    def test_only_padding_changes_the_live_result_and_abort_restores_binding(self):
        class Linear(torch.nn.Module):
            def forward(self, x):
                return x + len(x), None

        attn = NS(qkv_proj=torch.nn.Identity(), o_proj=Linear())
        model = NS(model=NS(layers=[NS(self_attn=attn, mlp=torch.nn.Identity())]))
        x = torch.ones((6, CFG.hidden), dtype=torch.bfloat16)
        for label, height in (("B1", 10), ("C", 6), ("O", 10)):
            probe = DecodeProbe(label, label != "B1", 2, CFG)
            rows = torch.cat((x, x[:4] * 9)) if label == "B1" else x
            with self.subTest(label=label), self.assertRaisesRegex(ValueError, "order"), probe.installed(model):
                y, bias = attn.o_proj(rows)
                self.assertIsNone(bias)
                self.assertTrue(torch.equal(y, rows + height))
                for name, size in (("repeat", height), ("short", 6), ("padded", 10)):
                    self.assertTrue(torch.equal(probe.replay[name], x[:2] + size))
                attn.o_proj(rows)
            self.assertNotIn("forward", vars(attn.o_proj))


def _receipts(folder, trial):
    path = folder / "requests.jsonl"
    worker = read(folder / "worker.json")
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    focus = rows[FOCUS + 1]
    label, group = trial["g32_label"], trial["pair"]
    # Every other stream has the same token pair. Move stream 11 across slots on successive trials.
    slot = (trial["index"] + 3) % 16
    if group != 3:
        focus["output_ids"][31] = worker["decode_ids"][slot] = 31000
    if label == "C":
        focus["output_ids"][44] = 31001
    if group == 5 and label == "O":
        worker["decode_lengths"][slot] += 1
        worker["decode_ids"][slot] = 32
        worker["top1"][slot] = 33
    focus["output_sha256"] = digest(focus["output_ids"])
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))

    a, b = "a" * 64, "b" * 64
    layers = [{field: [a] * 16 for field in FIELDS} for _ in range(LAYERS)]
    hidden = [a] * 16
    if label == "C":
        layers[0]["o_out"][slot] = layers[1]["written"][slot] = hidden[slot] = b
    if group == 2 and label == "O":
        layers[9]["history"][slot] = b
    repeat = layers[0]["o_out"].copy()
    if group == 4 and label == "C":
        repeat[slot] = a
    padded = [a] * 16
    if group == 5 and label == "C":
        padded[slot] = b
    worker.update(
        g32_label=label,
        g32=dict(
            o_rows=[2064 if label == "C" else 4112] * LAYERS,
            layers=layers,
            hidden=hidden,
            replay=dict(repeat=repeat, short=[b] * 16, padded=padded),
        ),
    )
    save(folder / "worker.json", worker)


class TestG32(unittest.TestCase):
    @classmethod
    @patch("test_g3_sizes._http_client", _streaming_client)
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.out = Path(tmp.name)
        root = cls.out / "C"
        root.mkdir()
        sweep = dict(model="/m", lengths=[4096], backgrounds=[16], pairs=6)
        plan = dict(**sweep, port=29587, g3=True, g32=True, nonce="3" * 32)
        cfg = dict(**sweep, seed=19884, bg_output=128, d_device=9, helper_device=10, link_port=29587)
        save(cls.out / "config.json", cfg)
        save(root / "g22.json", plan)
        sequence = trials(plan)
        audit = Audit(cls.out)
        for t in sequence:
            turns = make_trial(root, dict(cfg, background=16), plan, t, capture=partial(capture_arm, suffix=4096))
            _receipts(trial_dir(root, t), t)
            audit.add(t)
        _close_link(root, sequence, turns)
        cls.live = audit.finish()

    def test_repeat_and_kv_gates_prevent_false_restoration(self):
        result = verify(self.out)
        self.assertEqual(result["status"], "G32_REVIEW", result["errors"])
        self.assertEqual(result, self.live)
        self.assertEqual(result["link"]["calls"], 29 + 14 * 58)
        cell = result["cells"][0]
        self.assertEqual(
            cell["focus_summary"],
            dict(
                b1_c_matched=4,
                layer0_equal_input_different_output=4,
                layer0_replay_reproduced=3,
                matched=2,
                b1_c_differ=2,
                o_matches_b1=2,
                o_matches_c=0,
                o_matches_b1_hidden_and_kv=2,
            ),
        )
        self.assertEqual(cell["contrasts"]["B1-C"]["bg"]["11"][0]["first"], 44)
        self.assertFalse(cell["contrasts"]["B1-O"]["targets"])
        groups = cell["groups"]
        first = groups[0]["comparisons"]["B1-C"]
        self.assertEqual(first["first_stage"], dict(layer=0, field="o_out"))
        self.assertEqual(first["first_written"], dict(layer=1, field="written"))
        self.assertEqual(
            [g["comparisons"]["C-O"]["excluded"] for g in groups],
            [None, "different_kv", "ambiguous_slot", "unstable_repeat", "different_position", None],
        )
        for field in ("prompt_ids", "output_ids", "31001", "b" * 64, "tpot", "ttft"):
            self.assertNotIn(field, json.dumps(result))

    def test_cross_suite_and_mislabelled_padding_rejected(self):
        self.assertEqual(g3_verify.verify(self.out)["status"], "G3_FAIL")
        path = self.out / "C/02/C/worker.json"
        original = read(path)
        self.addCleanup(save, path, original)
        modified = read(path)
        modified["g32"]["o_rows"][12] = 2064
        save(path, modified)
        result = verify(self.out)
        self.assertEqual(result["status"], "G32_FAIL")
        self.assertIn("trial-2", result["errors"])
