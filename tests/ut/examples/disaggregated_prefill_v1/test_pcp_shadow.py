# SPDX-License-Identifier: Apache-2.0
"""CPU-only protocol and pairing tests for the PR #19884 experiment."""

import asyncio
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import httpx

from examples.disaggregated_prefill_v1.pcp_shadow import bench, report


class TestPCPShadow(unittest.TestCase):
    def test_stream_counts_ids_and_uses_final_fallback(self):
        local = dict(initial_route="decoder_local", final_route="decoder_local", admission_fallback=False)
        fallback = dict(local, final_route="pd", admission_fallback=True)
        events = [
            dict(choices=[], proxy_metrics=local),
            dict(choices=[dict(token_ids=[4, 5])], proxy_metrics=fallback),
            dict(choices=[dict(token_ids=[6])], proxy_metrics=fallback),
            dict(choices=[], usage=dict(completion_tokens=3, prompt_tokens=1), proxy_metrics=fallback),
        ]
        body = "".join("data: " + json.dumps(event) + "\n\n" for event in events)
        row = dict(arm="B", role="append", first_ns=None, done_ns=None, chunks=[])
        output = []

        async def read(text):
            transport = httpx.MockTransport(lambda req: httpx.Response(200, text=text))
            async with httpx.AsyncClient(transport=transport, base_url="http://proxy") as client:
                await bench.read_stream(client, dict(prompt=[3], max_tokens=3), {}, row, output)

        asyncio.run(read(body + "data: [DONE]\n\n"))
        self.assertEqual(output, [4, 5, 6])
        self.assertEqual([c[1] for c in row["chunks"]], [2, 1])
        self.assertTrue(row["admission_fallback"])
        self.assertEqual(row["final_route"], "pd")
        self.assertAlmostEqual(row["tpot_ms"], (row["done_ns"] - row["first_ns"]) / 2e6)
        with self.assertRaisesRegex(RuntimeError, "SSE error"):
            asyncio.run(read('data: {"error":{"message":"failed"}}\n\ndata: [DONE]\n\n'))

    def test_incomplete_or_unpaired_round_suppresses_delta(self):
        rows = {}
        for arm, latency in (("A", 5), ("B", 8)):
            rows[arm] = [
                dict(
                    index=0,
                    role=role,
                    seed=8,
                    round=1,
                    ok=True,
                    prompt_sha256="abc",
                    n_tokens=32,
                    output_sha256="out",
                    tpot_ms=latency,
                    ttft_ms=2,
                    chunks=[],
                    admission_fallback=False,
                    final_route="decoder_local" if arm == "B" and role == "append" else "pd",
                )
                for role in ("warm", "bg", "append")
            ]
        arms = {
            arm: {"all": report.stats(rs), "bg": report.stats(rs[1:2]), "append": report.stats(rs[2:])}
            for arm, rs in rows.items()
        }
        config = dict(mode="ab", sessions=1, background=1, rounds=1)
        self.assertEqual(report.compare(arms, rows, config)["bg_tpot_p95_delta_ms"], 3)
        self.assertFalse(report.compare(arms, rows, dict(config, rounds=2))["valid"])
        rows["B"][2]["prompt_sha256"] = "changed"
        invalid = report.compare(arms, rows, config)
        self.assertIsNone(invalid["bg_tpot_p95_delta_ms"])
        self.assertIn("prompt mismatch", invalid["pairs"][0]["errors"])

    def test_shadow_matches_decorated_ids_once_and_excludes_warmup(self):
        rows = [
            dict(role="append", round=n, request_id=f"req{n}", ok=True, final_route="decoder_local")
            for n in (0, 1, 2, 3)
        ]
        line = (
            "INFO append_pcp_shadow step=77 request='cmpl-req{}-0' local_hit=8192 start=8192 prompt=10240 "
            "scheduled=2048 block=128 generating_peers=8 reason=candidate would_owner=1024 would_helper=1024\n"
        )
        with TemporaryDirectory() as folder:
            log = Path(folder) / "decoder.log"
            log.write_text(
                line.format(0)
                + line.format(1).strip()
                + line.format(2).strip()
                + "127.0.0.1 - GET\n"
                + line.format(2)
                + line.format(3).replace("would_helper=1024", "would_helper=102")
            )
            observations = report.read_shadow(log, rows)
        self.assertEqual([(o["request_id"], o["would_helper"]) for o in observations], [("req1", 1024), ("req2", 1024)])


if __name__ == "__main__":
    unittest.main()
