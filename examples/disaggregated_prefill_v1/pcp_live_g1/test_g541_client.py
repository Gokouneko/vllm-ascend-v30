# SPDX-License-Identifier: Apache-2.0
"""Verify simultaneous P/D streams and the exact cached-decode window on CPU."""

import asyncio
import json
import sys
import tempfile
import unittest
from contextlib import asynccontextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import g541_client as client
from g1_verify import digest
from g22_plan import cache_salt
from g541_plan import OUTPUT, prompt
from test_launch_g1 import SHADOW


def simulate_client(spec, trial, folder, receipt):
    """Create synthetic SSE records from a validated full-batch worker window."""
    salt = cache_salt(spec["nonce"], trial["index"])
    clocks = receipt["times_ns"]
    metrics = dict(initial_route="pd", final_route="pd", admission_fallback=False)
    with (folder / "requests.jsonl").open("x") as log:
        for index in reversed(range(trial["load"])):
            ids = prompt(trial["seed"], index)
            offset = receipt["offsets"][index]
            before = [clocks[0] - offset + i for i in range(offset)]
            after = [clocks[-1] + 2 + i for i in range(OUTPUT - offset - len(clocks))]
            times = before + [t + 1 for t in clocks] + after
            output = list(range(OUTPUT))
            row = dict(
                mode=spec["mode"],
                port=spec["port"],
                turn="decode",
                role="bg",
                arm="S",
                ok=True,
                index=index,
                request_id=f"g541-{salt[:20]}-{index:03d}",
                cache_salt=salt,
                response_id=receipt["ids"][index],
                prompt_ids=ids,
                prompt_tokens=len(ids),
                prompt_sha256=digest(ids),
                output_ids=output,
                n_tokens=len(output),
                output_sha256=digest(output),
                send_ns=max(0, times[0] - 1_000_000),
                first_ns=times[0],
                last_ns=times[-1],
                done_ns=times[-1] + 1,
                chunks=[[t, 1] for t in times],
                proxy_metrics=dict(metrics, decoder_owner=f"0.0.0.0:{spec['port'] + 2}"),
                **metrics,
            )
            log.write(json.dumps(row) + "\n")


class TestDecodeClient(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.path = self.folder / "requests.jsonl"
        self.spec = dict(port=19100, nonce="g541", served_name="qwen", timeout=3, mode="graph")
        self.trial = dict(seed=39987, index=3, load=2, warmup=False)
        self.receipt = dict(
            ids=["req-A", "req-B"],
            offsets=[9, 63],
            times_ns=[1_000_000_000 + 16_000_000 * i for i in range(65)],
            replays=65,
        )

    def verify(self, **kwargs):
        return client.evidence(self.spec, self.trial, self.folder, dict(self.receipt, **kwargs))

    def logs(self):
        return [json.loads(line) for line in self.path.read_text().splitlines()]

    def test_shared_decode_window_and_merged_tokens(self):
        simulate_client(self.spec, self.trial, self.folder, self.receipt)
        rows = self.logs()
        self.assertEqual(self.verify()["prompt_hashes"], [digest(prompt(39987, i)) for i in range(2)])
        self.assertEqual(self.verify()["ttft_ms"], 1)
        # Different ramp lengths on these streams must not affect steady-state timings.
        for token, tpot, p95, merged in ((2, 16, 16, 0), (20, 16, None, 1), (8, None, None, 1), (73, None, None, 1)):
            with self.subTest(token=token):
                chunks = rows[1]["chunks"][:]
                chunks[token : token + 2] = [[chunks[token + 1][0], 2]]
                self.path.write_text("\n".join(map(json.dumps, [rows[0], dict(rows[1], chunks=chunks)])))
                result = self.verify()
                self.assertEqual(
                    (result["client_tpot_ms"], result["client_p95_ms"], result["merged_streams"]), (tpot, p95, merged)
                )

    def test_unmatched_trial_and_timestamps(self):
        simulate_client(self.spec, self.trial, self.folder, self.receipt)
        rows = self.logs()
        with self.assertRaisesRegex(ValueError, "binding"):
            self.verify(ids=self.receipt["ids"][::-1])
        with self.assertRaisesRegex(ValueError, "before"):
            self.verify(times_ns=[t + 2 for t in self.receipt["times_ns"]])
        for bad in (
            dict(index=0),
            dict(cache_salt="old"),
            dict(port=19101),
            dict(mode="eager"),
            dict(output_ids=[42] * 128),
            dict(prompt_sha256="stale"),
            dict(proxy_metrics=dict(rows[0]["proxy_metrics"], recovery_count=1)),
            dict(proxy_metrics=dict(rows[0]["proxy_metrics"], decoder_owner="0.0.0.0:19111")),
        ):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                self.path.write_text("\n".join(map(json.dumps, [dict(rows[0], **bad), rows[1]])))
                self.verify()

    async def drive(self, fail):
        gate = asyncio.Event()
        active = set()

        async def lines(rid):
            if fail:
                if rid.endswith("000"):
                    raise RuntimeError("mock disconnect")
                await asyncio.Event().wait()
            route = dict(initial_route="pd", final_route="pd", admission_fallback=False)
            yield "data: " + json.dumps(
                dict(id="cmpl-" + rid, choices=[dict(token_ids=list(range(128)))], proxy_metrics=route)
            )
            yield "data: [DONE]"

        @asynccontextmanager
        async def stream(method, path, *, json, headers):
            self.assertEqual((method, path), ("POST", "/v1/completions"))
            self.assertEqual(set(headers), {"X-Request-Id"})
            rid = headers["X-Request-Id"]
            self.assertEqual(json["prompt"], prompt(39987, int(rid[-3:])))
            self.assertEqual(json["max_tokens"], 128)
            self.assertTrue(json["ignore_eos"] and json["return_token_ids"])
            self.assertEqual(json["cache_salt"], cache_salt("g541", 3))
            active.add(rid)
            try:
                if len(active) == self.trial["load"]:
                    gate.set()
                await gate.wait()
                yield SimpleNamespace(status_code=200, aiter_lines=lambda: lines(rid))
            finally:
                active.remove(rid)

        @asynccontextmanager
        async def proxy(*, base_url, timeout, trust_env):
            self.assertEqual(base_url, "http://127.0.0.1:19100")
            try:
                yield SimpleNamespace(stream=stream)
            finally:
                self.assertFalse(active)

        with patch.object(sys, "path", [str(SHADOW), *sys.path]), patch("httpx.AsyncClient", proxy):
            await client.benchmark(self.spec, self.trial, self.folder)

    def test_simultaneous_streams(self):
        asyncio.run(self.drive(False))
        rows = self.logs()
        self.assertEqual(len(rows), 2)
        self.assertTrue(all(r["ok"] and r["n_tokens"] == 128 for r in rows))

    def test_sibling_cancelled_after_error(self):
        with self.assertRaisesRegex(RuntimeError, "mock disconnect"):
            asyncio.run(self.drive(True))
        errors = [r["error"] for r in self.logs()]
        self.assertEqual(len(errors), 2)
        self.assertTrue(any("CancelledError" in msg for msg in errors))
