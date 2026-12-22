# SPDX-License-Identifier: Apache-2.0
"""Exercise G3 append sizes through the real streaming client and offline worker audit."""

from __future__ import annotations

import asyncio
import io
import json
import sys
import tempfile
import unittest
from contextlib import asynccontextmanager, redirect_stdout
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch

import g2_client
from g1_verify import digest
from g2_audit import compare_rows, validate_rows
from g2_verify import MIXED, _arm, mixed_traffic
from test_g2_verify import engine_id, save
from test_launch_g1 import SHADOW

# Expected KV payload per direction in MiB. D also sends one int64 ID per H row.
KV_MIB = {1024: 56, 2048: 112, 3072: 168, 4096: 224, 6144: 336}


def _http_client(suffix, *, ready=32):
    release = asyncio.Event()

    @asynccontextmanager
    async def stream(method, path, *, json: dict, headers):
        rid = headers["X-Request-Id"]
        name = rid.rsplit("-", 1)[-1]
        expected = {"prime": 8161, "append": 8192 + suffix, "reuse": 8320 + suffix}.get(name, 256)
        if len(json["prompt"]) != expected:
            raise AssertionError(f"Unexpected prompt length for {name}")
        route = "decoder_local" if name in ("append", "reuse") else "pd"
        metrics = dict(initial_route=route, final_route=route, admission_fallback=False)
        yield NS(status_code=200, aiter_lines=lambda: lines(rid, name, metrics, json["max_tokens"]))

    async def lines(rid, name, metrics, n):
        def event(start, end):
            return "data: " + json.dumps(
                dict(id=f"cmpl-{rid}", choices=[dict(token_ids=list(range(start, end)))], proxy_metrics=metrics)
            )

        initial = min(n, ready)
        yield event(0, initial)
        if name == "append":
            release.set()
        if n > initial:
            await release.wait()
            yield event(initial, n)
        yield "data: [DONE]"

    @asynccontextmanager
    async def client(**kwargs):
        yield NS(stream=stream)

    return client


def capture_arm(folder, config, suffix, *, physical=None):
    """Generate a real SSE recording with independent synthetic PR shadow, D and H evidence."""
    folder.mkdir(exist_ok=True, parents=True)
    mode = folder.name
    split = (physical or mode) == "C"
    args = NS(**{**config, "port": 19000, "timeout": 2, "served_name": "qwen", "link_port": 29587})

    async def capture():
        with patch.dict(sys.modules, {"httpx": NS(AsyncClient=_http_client(suffix))}):
            return await g2_client.benchmark(args, mode, folder, cache_salt="cell", suffix=suffix)

    with patch.object(sys, "path", [str(SHADOW), *sys.path]), redirect_stdout(io.StringIO()):
        rows = asyncio.run(capture())
    turns = validate_rows(rows, config, mode, suffix=suffix)
    ids = turns["append"]["prompt_ids"]
    half, n = suffix // 2, args.background
    warm = dict(model=args.model, mode=mode, visible=str(args.d_device), pid=11, group_id=111)
    save(
        folder / "warm.json",
        dict(
            **warm,
            request=engine_id(turns["prime"]),
            prefix_sha256="a" * 64,
            calls=29 if split else 0,
            warm_ms=3,
            exchange_ms=1 if split else 0,
            tx_bytes=939524096 if split else 0,
            rx_bytes=8 if split else 0,
        ),
    )
    kv = KV_MIB[suffix] * 1024**2
    worker = dict(
        **warm,
        request=engine_id(turns["append"]),
        prompt_sha256=digest(ids),
        suffix_ids_sha256=digest(ids[-half:]),
        peers=[engine_id(bg) for bg in turns["bg"]],
        decode_lengths=[288] * n,
        decode_ids=[31] * n,
        top1=[32] * n + [0],
        vocab_size=32000,
        committed=True,
        reuse_request=engine_id(turns["reuse"]),
        reuse_hit=len(ids),
        kv_checked=split,
        warm_pages_match=True,
        mixed_ms=1,
        teardown_ms=0,
        calls=58 if split else 0,
        tx_bytes=kv + half * 8 if split else 0,
        rx_bytes=kv + 4096 if split else 0,
        exchange_ms=1 if split else 0,
        scheduled=n + suffix,
        counts=[n + (half if split else suffix)] * 28,
    )
    worker["mode"] = physical or mode
    save(folder / "worker.json", worker)
    shadow = []
    for name, step, hit, size, peers in (("append", 11, 8192, suffix, n), ("reuse", 44, len(ids), 128, 0)):
        helper_rows = 0 if size in (128, 1024) else size // 2
        shadow.append(
            dict(
                request_id=turns[name]["request_id"],
                round=turns[name]["round"],
                step=step,
                block=128,
                generating_peers=peers,
                start=hit,
                local_hit=hit,
                prompt=hit + size,
                scheduled=size,
                reason="candidate" if helper_rows else "short",
                would_helper=helper_rows,
                would_owner=size - helper_rows,
            )
        )
    save(folder / "shadow.json", shadow)
    if split:
        helper = dict(model=args.model, visible=str(args.helper_device), pid=22, group_id=222, helper_model=True)
        save(
            folder / "warm_helper.json",
            dict(
                **helper,
                request=engine_id(turns["prime"]),
                prefix_sha256="a" * 64,
                calls=29,
                warm_ms=3,
                exchange_ms=1,
                tx_bytes=8,
                rx_bytes=939524096,
            ),
        )
        save(
            folder / "helper.json",
            dict(
                **helper,
                request=worker["request"],
                prompt_sha256=digest(ids),
                token_sha256=digest(ids[-half:]),
                calls=58,
                tx_bytes=kv + 4096,
                rx_bytes=kv + half * 8,
                forward_ms=2,
                exchange_ms=2,
                counts=[half] * 28,
            ),
        )
    return turns


class TestG3Sizes(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.config = dict(seed=19884, background=2, bg_output=64, model="/m", d_device=9, helper_device=10)

    def _audit(self, folder, suffix):
        rows = [json.loads(line) for line in (folder / "requests.jsonl").read_text().splitlines()]
        turns = validate_rows(rows, self.config, folder.name, suffix=suffix)
        return _arm(folder, self.config, rows, turns, suffix=suffix)

    def test_all_shapes_and_default_compatibility(self):
        self.assertEqual(MIXED, (58, 234897408, 234885120))
        for suffix, background, output in ((1024, 1, 96), (2048, 2, 128), (4096, 2, 64), (6144, 3, 128)):
            self.config.update(background=background, bg_output=output)
            runs = {}
            for mode in ("B1", "C"):
                with self.subTest(mode=mode, suffix=suffix):
                    folder = self.root / str(suffix) / mode
                    runs[mode] = capture_arm(folder, self.config, suffix)
                    record = json.loads((folder / "armed.json").read_text())
                    self.assertEqual(record.get("suffix"), None if suffix == 4096 else suffix)
                    evidence = self._audit(folder, suffix)
                    expected_rows = (suffix // 2 if mode == "C" else suffix) + self.config["background"]
                    self.assertEqual(evidence["worker"]["counts"], [expected_rows] * 28)
                    self.assertEqual(evidence["shadow"][0]["reason"], "short" if suffix == 1024 else "candidate")
            self.assertTrue(compare_rows(runs["B1"], runs["C"])["same_prompts"])

    def test_wrong_size_or_traffic_fails(self):
        folder = self.root / "C"
        capture_arm(folder, self.config, 6144)
        with self.assertRaisesRegex(ValueError, "lengths"):
            self._audit(folder, 4096)
        helper = json.loads((folder / "helper.json").read_text())
        save(folder / "helper.json", {**helper, "tx_bytes": MIXED[2]})
        with self.assertRaisesRegex(ValueError, "bytes"):
            self._audit(folder, 6144)

    def test_short_forced_split_cannot_claim_scheduler_endorsement(self):
        folder = self.root / "C"
        capture_arm(folder, self.config, 1024)
        shadow = json.loads((folder / "shadow.json").read_text())
        shadow[0].update(reason="candidate", would_owner=512, would_helper=512)
        save(folder / "shadow.json", shadow)
        with self.assertRaisesRegex(ValueError, "scheduler observation"):
            self._audit(folder, 1024)

    def test_unsupported_lengths_are_rejected_before_injection(self):
        for bad in (0, 128, 1024.0, "1024", 8192):
            with self.subTest(suffix=bad):
                with self.assertRaisesRegex(ValueError, "suffix"):
                    mixed_traffic(bad)
                with self.assertRaisesRegex(ValueError, "suffix"):
                    validate_rows([], self.config, "C", suffix=bad)
                with self.assertRaisesRegex(ValueError, "suffix"):
                    capture_arm(self.root / "C", self.config, bad)
        self.assertFalse((self.root / "C/requests.jsonl").exists())
