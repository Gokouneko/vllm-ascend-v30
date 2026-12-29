# SPDX-License-Identifier: Apache-2.0
"""Exercise G5.37 streaming, cache branching and serial injection without an accelerator."""

import asyncio
import json
import sys
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch

import g59_inputs
import g537_client as client
from g1_verify import digest
from g537_plan import milestones
from test_g59_inputs import _Characters


class TestG537Client(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.args = NS(
            model=Path("/local/qwen"),
            served_name="qwen",
            g531_trigger=True,
            seed=39987,
            background=4,
            bg_output=256,
            injections=8,
            link_port=32100,
            timeout=2,
        )
        tokenizer = _Characters.from_file("/local/qwen/tokenizer.json")
        tokenizer.no_padding()
        tokenizer.no_truncation()
        mock = patch.object(g59_inputs, "_tokenizer", return_value=tokenizer)
        mock.start()
        self.addCleanup(mock.stop)

    async def simulate(self, count, *, fault=None, mode="C"):
        a = self.args
        a.injections = count
        slots = milestones(count)
        folder = self.root / f"{count}-{mode}-{fault}"
        folder.mkdir()
        for i in range(count):
            (folder / f"event-{i:02d}").mkdir()
        appended = [asyncio.Event() for _ in slots]
        requests = []
        ended = set()

        async def stream(_, payload, headers, r, output):
            requests.append((r["turn"], r["index"]))
            turn, index = requests[-1]
            self.assertEqual(payload["cache_salt"], "fresh")
            self.assertEqual(headers["X-Request-Id"], r["request_id"])
            self.assertEqual(headers.get("X-Session-ID"), r["session"])
            route = "decoder_local" if turn in ("append", "reuse") else "pd"
            r.update(
                initial_route=route,
                final_route=route,
                admission_fallback=False,
                send_ns=time.monotonic_ns(),
                response_id="response-" + r["request_id"],
            )
            r["proxy_metrics"] = dict(
                initial_route=route, final_route=route, admission_fallback=False, decoder_owner="D7"
            )

            def emit_to(n):
                while len(output) < n:
                    now = time.monotonic_ns()
                    r["first_ns"] = r["first_ns"] or now
                    r["last_ns"] = now
                    r["chunks"].append([now, 1])
                    output.append(len(output) + 100 * index)
                r["n_tokens"] = len(output)

            if turn == "bg":
                if index == 0 and fault == "timeout":
                    await asyncio.sleep(5)
                for i, ready in enumerate(slots):
                    emit_to(slots[1] if fault == "late" and i == 0 and index == 0 else ready)
                    await appended[i].wait()
            elif turn == "append":
                self.assertTrue(index == 0 or ("append", index - 1) in ended)
                arm = json.loads((folder / f"event-{index:02d}" / "armed.json").read_text())
                self.assertEqual(arm["prompt_sha256"], digest(payload["prompt"]))
                self.assertEqual((arm["mode"], arm["port"], arm["background"]), (mode, a.link_port, a.background))
                self.assertEqual(len(arm["background_requests"]), a.background)
                if fault == "retry":
                    r["proxy_metrics"]["recovered"] = True
                if fault == "wrong_owner":
                    r["proxy_metrics"]["decoder_owner"] = "D4"
                if fault == "fallback":
                    r["admission_fallback"] = True
                await asyncio.sleep(0)
            elif turn == "reuse":
                self.assertTrue(all(("bg", i) in ended for i in range(a.background)))
            emit_to(payload["max_tokens"])
            r["done_ns"] = time.monotonic_ns()
            ended.add((turn, index))
            if turn == "append":
                appended[index].set()

        with patch.dict(sys.modules, bench=NS(read_stream=stream)):
            rows = await client.turns(a, mode, folder, None, cache_salt="fresh")
        self.assertEqual(rows, [json.loads(s) for s in (folder / "requests.jsonl").read_text().splitlines()])
        self.assertEqual(len({r["request_id"] for r in rows}), a.background + count + 2)
        self.assertEqual(requests[-1], ("reuse", 0))
        return rows

    async def test_branching_and_final_reuse(self):
        for count in (1, 2, 4, 8):
            with self.subTest(count=count):
                self.args.background = 16 if count == 8 else 4
                rows = await self.simulate(count, mode="B1" if count in (1, 4) else "C")
                prime, *_, last, reuse = rows
                bg = [r for r in rows if r["turn"] == "bg"]
                history = prime["prompt_ids"] + prime["output_ids"]
                self.assertEqual(len(history), 8193)
                self.assertEqual([r["prompt_tokens"] for r in bg], [128] * self.args.background)
                self.assertTrue(all(r["n_tokens"] == 256 and not r["session"] for r in bg))
                adds = [r for r in rows if r["turn"] == "append"]
                self.assertEqual(len(adds), count)
                self.assertEqual(len({tuple(r["prompt_ids"][8192:8320]) for r in adds}), count)
                for i, r in enumerate(adds):
                    task = g59_inputs.for_run(vars(self.args), self.args.seed + i, 4096)
                    self.assertEqual(r["prompt_ids"], history + task["append"])
                    self.assertEqual((r["prompt_tokens"], r["n_tokens"]), (12288, 20))
                    self.assertEqual(r["session"], prime["session"])
                    self.assertEqual(r["index"], i)
                    for stream in bg:
                        self.assertEqual(sum(n for t, n in stream["chunks"] if t < r["send_ns"]), milestones(count)[i])
                self.assertEqual((reuse["prompt_tokens"], reuse["n_tokens"]), (12416, 32))
                self.assertEqual(
                    reuse["prompt_ids"], last["prompt_ids"] + last["output_ids"] + [ord("-")] * 12 + task["reuse"]
                )

    async def test_abort_on_routing_failure_or_missed_injection(self):
        for fault, msg in (
            ("retry", "recovery"),
            ("wrong_owner", "decoder_owner"),
            ("fallback", "fallback"),
            ("late", "missed"),
        ):
            with self.subTest(fault=fault), self.assertRaisesRegex(ValueError, msg):
                await self.simulate(2, fault=fault)
        self.args.timeout = 0.1
        with self.assertRaises(asyncio.TimeoutError):
            await self.simulate(2, fault="timeout")

    async def test_reject_duplicate_suffix_blocks(self):
        task = g59_inputs.for_run(vars(self.args), self.args.seed, 4096)
        with patch.object(g59_inputs, "for_run", return_value=task), self.assertRaisesRegex(ValueError, "cached"):
            client.prompts(vars(self.args), self.args.seed, 2)
