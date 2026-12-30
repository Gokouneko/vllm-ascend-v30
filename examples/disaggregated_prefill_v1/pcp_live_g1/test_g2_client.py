# SPDX-License-Identifier: Apache-2.0
"""Deterministic interleaved SSE streams for the G2 injection barrier and overlap checks."""

from __future__ import annotations

import asyncio
import io
import json
import sys
import tempfile
import unittest
from contextlib import asynccontextmanager, redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import g2_client
import g59_inputs
import launch_g1
from g2_audit import validate_rows
from test_g59_inputs import _Characters
from test_launch_g1 import SHADOW, Session


class Streams:
    """The second stream pauses at 31. All normally finish after the append's first token."""

    def __init__(self, folder, fault=None, count=2):
        self.folder = folder
        self.count = count
        self.fault = fault
        self.ready = set()
        self.ended = set()
        self.release = asyncio.Event()
        self.drained = asyncio.Event()
        self.armed = None
        self.payloads = {}

    @asynccontextmanager
    async def stream(self, method, path, *, json: dict, headers):
        rid = headers["X-Request-Id"]
        self.payloads[rid] = json
        length = len(json["prompt"])
        bg = length == 256
        if bg == ("X-Session-ID" in headers):
            raise AssertionError("Only the target uses a session")
        local = length in (12288, 12416)
        route = "decoder_local" if local else "pd"
        metrics = dict(initial_route=route, final_route=route, admission_fallback=False)
        if self.fault != "old_proxy":
            metrics["decoder_owner"] = "D2" if self.fault == "owner" and bg else "D1"
        if self.fault == "fallback" and length == 12288:
            metrics.update(final_route="pd", admission_fallback=True)
        yield SimpleNamespace(status_code=200, aiter_lines=lambda: self.lines(length, rid, metrics))

    async def lines(self, length, rid, metrics):
        def chunk(ids):
            return "data: " + json.dumps(
                dict(id=f"cmpl-{rid}", choices=[dict(token_ids=list(ids))], proxy_metrics=metrics)
            )

        if length == 256:
            yield chunk(range(31))
            if rid.endswith("001"):
                await asyncio.sleep(0.015)
            self.ready.add(rid)
            yield chunk([31])
            if self.fault != "early":
                await self.release.wait()
            yield chunk(range(32, 64))
            self.ended.add(rid)
            if len(self.ended) == self.count:
                self.drained.set()
        elif length == 12288:
            if len(self.ready) != self.count:
                raise AssertionError("Injected before all streams produced 32 tokens")
            self.armed = json.loads((self.folder / "armed.json").read_text())
            if self.fault == "late":
                self.release.set()
                await self.drained.wait()
            yield chunk([0])
            if self.fault != "fallback":
                self.release.set()
            yield chunk(range(1, 32))
        else:
            if length == 12416 and len(self.ended) != self.count:
                raise AssertionError("The reuse check must be isolated")
            yield chunk(range(32))
        yield "data: [DONE]"


class TestG2Client(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.a = SimpleNamespace(
            background=2, bg_output=64, timeout=2, model="/m", link_port=29587, seed=19884, served_name="qwen"
        )
        paths = patch.object(sys, "path", [str(SHADOW), *sys.path])
        paths.start()
        self.addCleanup(paths.stop)

    def run_client(self, label, mode, fault=None, *, cache_salt=None):
        folder = self.root / label
        folder.mkdir()

        async def run():
            streams = Streams(folder, fault, self.a.background)
            return streams, await g2_client.turns(self.a, mode, folder, streams, cache_salt=cache_salt)

        with redirect_stdout(io.StringIO()):
            streams, rows = asyncio.run(run())
        recorded = [json.loads(line) for line in (folder / "requests.jsonl").read_text().splitlines()]
        self.assertEqual({r["request_id"]: r for r in recorded}, {r["request_id"]: r for r in rows})
        for row in recorded:
            for item in (row, streams.payloads[row["request_id"]]):
                if cache_salt is None:
                    self.assertNotIn("cache_salt", item)
                else:
                    self.assertEqual(item["cache_salt"], cache_salt)
        target = [r for r in rows if r["role"] != "bg"]
        bg = [r for r in rows if r["role"] == "bg"]
        self.assertEqual(streams.armed["prompt_sha256"], target[1]["prompt_sha256"])
        self.assertEqual(
            streams.armed["background_requests"],
            [dict(request_id=r["request_id"], response_id=r["response_id"]) for r in bg],
        )
        for row in bg:
            self.assertLess(row["chunks"][1][0], target[1]["send_ns"])
            self.assertLess(target[1]["first_ns"], row["last_ns"])
            self.assertLess(row["done_ns"], target[2]["send_ns"])
            self.assertEqual(row["output_ids"], list(range(64)))
        return target, bg

    def test_high_load_only_for_planned_g540_streams(self):
        self.a.background = 32
        with self.assertRaises(ValueError):
            self.run_client("legacy", "C")
        self.a.experiment = "G5"
        self.a.g540_load = True
        self.a.owner_loads = [24]
        with self.assertRaises(ValueError):
            self.run_client("not-planned", "C")
        self.a.owner_loads = [24, 32]
        for load in self.a.owner_loads:
            self.a.background = load
            _, bg = self.run_client(str(load), "C")
            self.assertEqual(len(bg), load)

    def test_fixed_reuse_changes_only_the_post_timing_follow_up(self):
        tokenizer = _Characters()
        tokenizer.no_padding()
        tokenizer.no_truncation()
        self.a.experiment = "G5"
        self.a.g520 = self.a.g538_sweep = self.a.g540_load = True
        with patch.object(g59_inputs, "_tokenizer", return_value=tokenizer):
            ordinary, bg = self.run_client("conversation", "B1")
            validate_rows(ordinary + bg, vars(self.a), "B1")
            self.a.fixed_reuse = True
            pinned, other_bg = self.run_client("fixed", "C")
            validate_rows(pinned + other_bg, vars(self.a), "C")
            with self.assertRaises(ValueError):
                validate_rows(ordinary + bg, vars(self.a), "B1")
            with self.assertRaises(ValueError):
                validate_rows(pinned + other_bg, dict(vars(self.a), fixed_reuse=False), "C")
        for left, right in zip(ordinary + bg, pinned + other_bg):
            self.assertEqual(left["output_ids"], right["output_ids"])
            if left["turn"] != "reuse":
                self.assertEqual(left["prompt_ids"], right["prompt_ids"])
        self.assertEqual(
            pinned[2]["prompt_ids"], pinned[1]["prompt_ids"] + [ord("-")] * 32 + ordinary[2]["prompt_ids"][-96:]
        )

    def test_injection_and_identical_g1_history(self):
        with redirect_stdout(io.StringIO()):
            native = asyncio.run(launch_g1.turns(self.a, "B1", self.root, Session(self.root)))
        baseline, bg = self.run_client("B1", "B1", "old_proxy")
        split, split_bg = self.run_client("C", "C")
        for run in (baseline, split):
            self.assertEqual([r["prompt_ids"] for r in run], [r["prompt_ids"] for r in native])
        self.assertEqual([r["prompt_ids"] for r in bg], [r["prompt_ids"] for r in split_bg])

    def test_trial_cache_salt_is_shared_by_all_requests_without_changing_tokens(self):
        a, bg_a = self.run_client("first", "C", cache_salt="trial-0")
        b, bg_b = self.run_client("second", "B1", cache_salt="trial-1")
        self.assertEqual([r["prompt_ids"] for r in a + bg_a], [r["prompt_ids"] for r in b + bg_b])
        with self.assertRaisesRegex(ValueError, "cache salt"):
            self.run_client("bad", "C", cache_salt=" ")

    def test_inadequate_overlap_routing_and_cancellation(self):
        for fault, reason in (
            ("early", "before injection"),
            ("late", "cover append TTFT"),
            ("owner", "decoder_owner"),
            ("fallback", "admission fallback"),
        ):
            with self.subTest(fault=fault):
                with self.assertRaisesRegex(RuntimeError, reason):
                    self.run_client(fault, "B1", fault)
                records = [json.loads(line) for line in (self.root / fault / "requests.jsonl").read_text().splitlines()]
                self.assertFalse(any(r["turn"] == "reuse" for r in records))
                if fault == "fallback":
                    cancelled = [r for r in records if r["role"] == "bg" and "Cancelled" in r.get("error", "")]
                    self.assertEqual(len(cancelled), 2)
