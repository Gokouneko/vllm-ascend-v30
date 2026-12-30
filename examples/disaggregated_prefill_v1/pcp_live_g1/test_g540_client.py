# SPDX-License-Identifier: Apache-2.0
"""Drive real SSE parsing against simulated per-helper endpoints and audit the raw streams."""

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
import g540_client as client
from g1_verify import digest
from g22_plan import cache_salt
from test_g2_client import Streams
from test_launch_g1 import SHADOW

SPEC = dict(devices=[6, 7, 10, 11], port=19100, nonce="G540")
PORTS = {6: 19100, 7: 19103, 10: 19105}


def simulate_helpers(folder, spec, trial, append):
    """Add per-helper logs and cached-decode handoffs to a synthetic G5.38 owner trial."""
    if not trial["helper_load"]:
        return
    clocks = json.loads((folder / "worker.json").read_text())["g516"]
    begin, end = clocks["mixed_start_ns"], clocks["logits_ready_ns"]
    salt = cache_salt(spec["nonce"], trial["index"])
    bg = next(
        row for row in map(json.loads, (folder / "requests.jsonl").read_text().splitlines()) if row["turn"] == "bg"
    )
    if not bg["first_ns"] < append["send_ns"] < begin < end < append["first_ns"] < bg["last_ns"]:
        raise AssertionError("Expected G5.38 timestamps enclosing the mixed forward")
    chunks = [[bg["first_ns"] + i, 1] for i in range(32)] + [[bg["last_ns"] - 95 + i, 1] for i in range(96)]
    with (folder / client.LOG).open("x") as log:
        for position, device in enumerate(spec["devices"]):
            if device == trial["owner"]:
                continue
            port = spec["port"] + (2 * position + 1 if position else 0)
            decoder = f"0.0.0.0:{spec['port'] + 2 * position + 2}"
            requests = []
            for i in range(trial["helper_load"]):
                rid = f"g540-{salt[:20]}-d{device}-{i:03d}"
                response = f"cmpl-{rid}"
                prompt = client.helper_prompt(trial["seed"], device, i)
                row = dict(
                    bg,
                    turn="helper",
                    index=i,
                    request_id=rid,
                    response_id=response,
                    prompt_ids=prompt,
                    prompt_sha256=digest(prompt),
                    device=device,
                    port=port,
                    chunks=chunks,
                    proxy_metrics=dict(bg["proxy_metrics"], decoder_owner=decoder),
                )
                log.write(json.dumps(row) + "\n")
                requests.append(dict(request=response + "-0", prompt_sha256=row["prompt_sha256"]))
            ids = [r["request"] for r in requests]
            probe = dict(
                index=trial["index"],
                mode=trial["mode"],
                seed=trial["seed"],
                device=device,
                requests=requests,
                scheduled=dict.fromkeys(ids, 1),
                cached_ids=ids,
                decode_steps_before=31,
                start_ns=begin,
                resume_ns=end,
            )
            (folder / f"g540-{device}.json").write_text(json.dumps(probe))


class TestHelperClient(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        paths = patch.object(sys, "path", [str(SHADOW), *sys.path])
        paths.start()
        self.addCleanup(paths.stop)

    def run_trial(self, mode, load=1, fail=False):
        folder = self.root / mode
        folder.mkdir()
        trial = dict(index=int(mode == "C"), seed=39987, helper_load=load, owner=11, mode=mode)
        salt = cache_salt(SPEC["nonce"], trial["index"])
        args = SimpleNamespace(
            background=2,
            bg_output=64,
            seed=trial["seed"],
            served_name="qwen",
            model="/m",
            link_port=31587,
            timeout=3,
            g540_helpers=PORTS,
            helper_load=load,
        )

        async def run():
            owner = Streams(folder)
            closed = []

            @asynccontextmanager
            async def proxy(*, base_url, trust_env, timeout):
                port = int(base_url.split(":")[-1])
                device = next(d for d in PORTS if PORTS[d] == port)

                @asynccontextmanager
                async def stream(method, path, *, json, headers):
                    rid = headers["X-Request-Id"]
                    index = int(rid.split("-")[-1])
                    self.assertEqual((method, path), ("POST", "/v1/completions"))
                    self.assertEqual(json["prompt"], client.helper_prompt(trial["seed"], device, index))
                    self.assertEqual((json["cache_salt"], json["max_tokens"]), (salt, 128))
                    self.assertTrue(json["ignore_eos"] and json["stream"] and json["return_token_ids"])
                    self.assertNotIn("X-Session-ID", headers)
                    yield SimpleNamespace(status_code=200, aiter_lines=lambda: lines(rid))

                async def lines(rid):
                    route = dict(initial_route="pd", final_route="pd", admission_fallback=False)
                    route["decoder_owner"] = f"0.0.0.0:{19102 + 2 * SPEC['devices'].index(device)}"

                    def chunk(tokens):
                        event = dict(id=f"cmpl-{rid}", proxy_metrics=route, choices=[dict(token_ids=tokens)])
                        return "data: " + json.dumps(event)

                    for i in range(3):
                        yield chunk([i])
                    if device == 10:
                        # Delay one endpoint beyond the owner's ordinary injection barrier.
                        await asyncio.sleep(0.035)
                        self.assertFalse((folder / "armed.json").exists())
                        if fail:
                            raise RuntimeError("test helper disconnect")
                    yield chunk([3])
                    await owner.release.wait()
                    if device == 7:
                        yield chunk(list(range(4, 128)))
                    else:
                        for i in range(4, 128):
                            yield chunk([i])
                    yield "data: [DONE]"

                try:
                    yield SimpleNamespace(stream=stream)
                finally:
                    closed.append(port)

            with patch("httpx.AsyncClient", proxy):
                try:
                    rows = await g2_client.turns(args, mode, folder, owner, cache_salt=salt)
                finally:
                    self.assertCountEqual(closed, PORTS.values() if load else [])
            self.assertEqual(len(rows), 5)
            self.assertEqual(len(owner.armed["background_requests"]), 2)
            return next(r for r in rows if r["turn"] == "append")

        with redirect_stdout(io.StringIO()):
            return folder, trial, asyncio.run(run())

    def test_both_arms_and_idle(self):
        lhs = client.evidence(self.root / "idle", SPEC, dict(helper_load=0), {})
        self.assertEqual(lhs, [])
        prompts = []
        load = 24
        for mode in ("B1", "C"):
            folder, trial, append = self.run_trial(mode, load=load)
            streams = client.evidence(folder, SPEC, trial, append)
            self.assertEqual([(s["device"], s["index"]) for s in streams], [(d, i) for d in PORTS for i in range(load)])
            for row in streams:
                self.assertEqual(row["response_id"], "cmpl-" + row["request_id"])
                self.assertEqual(row["before"], 4)
                self.assertGreater(row["last_ns"], append["first_ns"])
                self.assertEqual(row["tpot_ms"], (row["last_ns"] - row["first_ns"]) / 1e6 / 127)
                self.assertEqual(row["max_gap_ms"] is None, row["device"] == 7)
            prompts.append([r["prompt_sha256"] for r in streams])
        self.assertEqual(prompts[0], prompts[1])
        self.assertEqual(len(set(prompts[0])), 3 * load)

    def test_reject_unmatched_or_nonoverlapping_logs(self):
        folder, trial, append = self.run_trial("C")
        path = folder / client.LOG
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        for change in (
            dict(port=9999),
            dict(request_id="stale"),
            dict(cache_salt="wrong"),
            dict(output_sha256="wrong"),
            dict(index=2),
            dict(prompt_ids=[1] * 256),
            dict(n_tokens=99),
            dict(proxy_metrics=dict(rows[0]["proxy_metrics"], recovered=True)),
            dict(proxy_metrics=dict(rows[0]["proxy_metrics"], decoder_owner="0.0.0.0:19108")),
        ):
            with self.subTest(change=change), self.assertRaises(ValueError):
                path.write_text("\n".join(map(json.dumps, [dict(rows[0], **change), *rows[1:]])))
                client.evidence(folder, SPEC, trial, append)
        path.write_text("\n".join(map(json.dumps, rows)))
        with self.assertRaisesRegex(ValueError, "span the append"):
            client.evidence(folder, SPEC, trial, dict(append, first_ns=rows[0]["last_ns"]))
        with self.assertRaisesRegex(ValueError, "span the append"):
            client.evidence(folder, SPEC, trial, dict(append, send_ns=rows[0]["chunks"][3][0]))
        with self.assertRaisesRegex(ValueError, "idle"):
            client.evidence(folder, SPEC, dict(trial, helper_load=0), append)

    def test_cancel_siblings_and_no_append_after_failure(self):
        with self.assertRaisesRegex(RuntimeError, "test helper disconnect"):
            self.run_trial("C", fail=True)
        folder = self.root / "C"
        rows = [json.loads(line) for line in (folder / client.LOG).read_text().splitlines()]
        self.assertFalse((folder / "armed.json").exists())
        self.assertEqual(sum("CancelledError" in r["error"] for r in rows), 2)
        self.assertFalse(any(r["ok"] for r in rows))

    def test_idle_has_no_helper_log(self):
        folder, trial, append = self.run_trial("B1", load=0)
        self.assertEqual(client.evidence(folder, SPEC, trial, append), [])
        self.assertFalse((folder / client.LOG).exists())
