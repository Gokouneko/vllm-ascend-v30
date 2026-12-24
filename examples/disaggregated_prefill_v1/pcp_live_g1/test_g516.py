# SPDX-License-Identifier: Apache-2.0
"""Replay a layer-synchronized experiment with matched repeats and monotonic append clocks."""

import json
import sys
import tempfile
import unittest
from collections import Counter
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import g5_verify
import g59_inputs
import g513_verify
import launch_g5
from g5_plan import resolve, save, topology, trial_dir, trials
from g516_verify import ttft_phases
from test_g5_verify import _load
from test_g59_inputs import _Characters
from test_g515 import simulate as simulate_layer
from test_launch_g1 import SHADOW


def simulate(root, spec, trial):
    simulate_layer(root, spec, trial)
    folder = trial_dir(root, trial)
    route = resolve(topology(spec), trial, trial["suffix"])
    rows = [json.loads(line) for line in (folder / "requests.jsonl").read_text().splitlines()]
    append = next(row for row in rows if row["turn"] == "append")
    send = append["send_ns"]
    # Fit all simulated activity inside the CPU client's actual (short) TTFT.
    part = (append["first_ns"] - send) // 8
    for rank, device in enumerate(route.order):
        path = folder / (f"helper-{device}.json" if rank else "worker.json")
        row = _load(path)
        if not rank:
            row["mixed_ms"] = 4 * part / 1e6
            row["g516"] = dict(
                worker_entry_ns=send + part, mixed_start_ns=send + 2 * part, logits_ready_ns=send + 7 * part
            )
        if route.width > 1:
            first = {(4, 5, 6, 7): 1, (4, 5): 4, (6, 7): 10}[route.members]
            row["g510"].update(created_trial=first, reused=trial["index"] != first)
            row["exchange_ms"] = 2 * part / 1e6
            for key in ("ids_exchange_ms", "kv_exchange_ms", "hidden_exchange_ms"):
                row["g515"][key] *= part / 1e6
        save(path, row)


class TestG516(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        stack = ExitStack()
        cls.addClassCleanup(stack.close)
        cls.root = Path(stack.enter_context(tempfile.TemporaryDirectory()))
        args = ["--g516", "--dry-run", "--exp-dir", str(SHADOW), "--model", "/local/qwen", "--out", str(cls.root)]
        with patch.object(sys, "path", sys.path[:]):
            save(cls.root / "plan.json", vars(launch_g5.parse(args)))
        cls.spec = _load(cls.root / "plan.json")
        cls.sequence = trials(cls.spec)
        tokenizer = _Characters.from_file("/local/qwen/tokenizer.json")
        tokenizer.no_padding()
        tokenizer.no_truncation()
        stack.enter_context(patch.object(g59_inputs, "_tokenizer", return_value=tokenizer))
        stack.enter_context(patch.object(g59_inputs, "score", return_value=True))
        for trial in cls.sequence:
            simulate(cls.root, cls.spec, trial)
        cls.report = g5_verify.verify(cls.root)

    def test_balanced_layer_runs(self):
        report = self.report
        self.assertEqual(report["status"], "G516_PASS")
        self.assertEqual((report["trials"], report["pcp_trials"], report["groups_closed"]), (135, 83, 3))
        self.assertEqual((report["warmup_trials"], report["timing_trials"], report["audit_trials"]), (12, 96, 24))
        for device in self.spec["devices"]:
            orders = Counter(c["order"] for c in report["cases"] if c["owner"] == device)
            self.assertEqual(orders, {"ABBA": 3, "BAAB": 3})
        for block in report["by_length"].values():
            self.assertEqual(block["timing"]["mixed_to_logits_ms"]["n"], 12)
            # The mock SSE stream merges chunks. Only the 16-token windows are unavailable.
            self.assertEqual(block["timing"]["bg_event16_excess_ms"]["n"], 0)
        for case in report["cases"]:
            for slot, arm in case["arms"].items():
                native = slot.startswith("native")
                self.assertEqual((arm["poll_ms"], arm["hot_method"]), (0, "native") if native else (1, "layer"))
                self.assertEqual(arm["prefix_method"], "native" if native else "packed")
                self.assertIs(arm["readback"]["kv_checked"], slot == "audit")
                timing = arm["timing"]
                phases = (
                    "append_to_worker_ms",
                    "worker_to_mixed_ms",
                    "mixed_ms",
                    "mixed_to_logits_ms",
                    "logits_to_first_ms",
                )
                self.assertAlmostEqual(sum(timing[k] for k in phases), timing["append_ttft_ms"])
        with self.assertRaises(ValueError):
            g513_verify.verify(self.root)

    def test_summary_round_trip(self):
        path = self.root / "summary.json"
        save(path, self.report, compact=True)
        self.assertEqual(path.read_text().count("\n"), 1)
        self.assertNotIn("prompt_ids", path.read_text())
        self.assertEqual(_load(path), self.report)

    def test_reject_invalid_clocks(self):
        turns = dict(append=dict(send_ns=1_000_000, first_ns=9_000_000))
        clocks = dict(worker_entry_ns=2_000_000, mixed_start_ns=3_000_000, logits_ready_ns=8_000_000)
        worker = dict(mixed_ms=4, g516=clocks)
        self.assertEqual(list(ttft_phases(worker, turns).values()), [1.0] * 4)
        for change in (
            dict(worker_entry_ns=1),
            dict(mixed_start_ns=1_999_999),
            dict(logits_ready_ns=6_999_999),
            dict(logits_ready_ns=9_000_001),
            dict(logits_ready_ns=True),
        ):
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, "G5.16"):
                ttft_phases(dict(worker, g516=dict(clocks, **change)), turns)
        with self.assertRaisesRegex(ValueError, "G5.16"):
            ttft_phases({}, turns)
