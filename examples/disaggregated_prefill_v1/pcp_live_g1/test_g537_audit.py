# SPDX-License-Identifier: Apache-2.0
"""Check multi-injection evidence with deterministic local streams and a character tokenizer."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import g59_inputs
import g537_client
from g1_verify import digest
from g22_plan import cache_salt
from g537_audit import validate
from g537_plan import APPEND_OUTPUT, BG_OUTPUT, milestones
from test_g59_inputs import _Characters


def simulate_client(folder, spec, trial, *, leak=False):
    """Create per-event and out-of-order client records for a G5.37 test trial."""
    k, load, seed = trial["injections"], trial["background"], trial["seed"]
    mode = trial["mode"]
    session = f"g537-{mode}-{trial['index']:032x}"
    salt = cache_salt(spec["nonce"], trial["index"])
    prime_ids, tasks = g537_client.prompts(spec, seed, k)

    def row(turn, index, prompt, send, text, size):
        suffix = f"-{index:03d}" if turn in ("bg", "append") else ""
        request = f"{session}-{turn}{suffix}"
        output = list(map(ord, text.ljust(size)))
        route = "pd" if turn in ("prime", "bg") else "decoder_local"
        proxy = dict(initial_route=route, final_route=route, admission_fallback=False, decoder_owner="D7")
        chunks = [[(send + i + 1) * 1000000, 1] for i in range(size)]
        return dict(
            turn=turn,
            mode=mode,
            arm="S",
            round={"prime": 1, "reuse": 3}.get(turn, 2),
            role={"prime": "warm", "bg": "bg"}.get(turn, "append"),
            seed=seed,
            index=index,
            request_id=request,
            response_id=f"response-{request}",
            session=None if turn == "bg" else session,
            ok=True,
            cache_salt=salt,
            prompt_ids=prompt,
            prompt_sha256=digest(prompt),
            prompt_tokens=len(prompt),
            output_ids=output,
            output_sha256=digest(output),
            n_tokens=len(output),
            chunks=chunks,
            send_ns=int(send * 1000000),
            first_ns=int(chunks[0][0]),
            last_ns=int(chunks[-1][0]),
            done_ns=int(chunks[-1][0]) + 1,
            proxy_metrics=proxy,
            **proxy,
        )

    prime = row("prime", 0, prime_ids, 0, "ok", 32)
    history = prime_ids + prime["output_ids"]
    bg = [row("bg", i, ids, 40, "bg", BG_OUTPUT) for i, ids in enumerate(g537_client.background_prompts(seed, load))]
    appends = []
    for i, ready in enumerate(milestones(k)):
        task = tasks[i]
        answer = task["answers"]["append"]
        if i == k - 1 and leak:
            answer += " " + task["answers"]["reuse"]
        request = row("append", i, history + task["append"], 41 + ready, answer, APPEND_OUTPUT)
        appends.append(request)
        event = folder / f"event-{i:02d}"
        event.mkdir(exist_ok=True)
        armed = dict(
            mode=mode,
            port=trial["port"],
            model=str(spec["model"]),
            prompt_sha256=request["prompt_sha256"],
            background=load,
            background_requests=[dict(request_id=r["request_id"], response_id=r["response_id"]) for r in bg],
        )
        (event / "armed.json").write_text(json.dumps(armed))
    last = appends[-1]
    prompt = last["prompt_ids"] + last["output_ids"] + tasks[-1]["reuse"]
    reuse = row("reuse", 0, prompt, 50 + BG_OUTPUT, tasks[-1]["answers"]["reuse"], 32)
    write_rows(folder, [prime, *bg, *appends, reuse])
    return prime, bg, appends, reuse


def write_rows(folder, rows):
    (folder / "requests.jsonl").write_text("".join(json.dumps(r) + "\n" for r in reversed(rows)))


class TestG537Audit(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        tokenizer = _Characters()
        tokenizer.no_padding()
        tokenizer.no_truncation()
        mock = patch.object(g59_inputs, "_tokenizer", return_value=tokenizer)
        mock.start()
        self.addCleanup(mock.stop)
        self.spec = dict(nonce="one", model="/local/qwen", g531_trigger=True)
        self.trial = dict(index=3, mode="C", injections=2, port=29000, seed=10001, background=4, suffix=4096)

    def test_rebuild_history_and_quality(self):
        for k, mode, load in ((1, "B1", 4), (2, "C", 16), (4, "B1", 4), (8, "C", 16)):
            with self.subTest(k=k):
                trial = dict(self.trial, injections=k, mode=mode, background=load)
                expected = simulate_client(self.root, self.spec, trial, leak=k == 2)
                *actual, quality = validate(self.root, self.spec, trial)
                self.assertEqual(tuple(actual), expected)
                self.assertEqual(quality["append_correct"], [True] * k)
                self.assertEqual(len(set(quality["append_inputs"])), k)
                self.assertEqual(len(quality["background_outputs"]), load)
                self.assertTrue(quality["reuse_correct"])
                self.assertEqual(quality["reuse_leaked"], k == 2)

    def test_wrong_ids_salt_routing_history_or_schedule(self):
        prime, bg, appends, reuse = simulate_client(self.root, self.spec, self.trial)
        first, last = appends
        wrong = first["prompt_ids"] + first["output_ids"] + reuse["prompt_ids"][-108:]
        rows = [prime, *bg, first, last, reuse]
        for index, edit in (
            (0, dict(cache_salt="other")),
            (2, dict(session=prime["session"])),
            (3, dict(proxy_metrics=dict(bg[2]["proxy_metrics"], recovered=True))),
            (4, dict(proxy_metrics=dict(bg[3]["proxy_metrics"], decoder_owner="D4"))),
            (5, dict(done_ns=last["send_ns"] + 1)),
            (6, dict(send_ns=first["done_ns"] + 1)),
            (6, dict(response_id=prime["response_id"])),
            (6, dict(admission_fallback=True)),
            (6, dict(output_sha256="bad")),
            (6, dict(index=0)),
            (7, dict(prompt_ids=wrong, prompt_sha256=digest(wrong))),
        ):
            with self.subTest(index=index, changed=list(edit)):
                data = rows.copy()
                data[index] = dict(data[index], **edit)
                write_rows(self.root, data)
                with self.assertRaises(ValueError):
                    validate(self.root, self.spec, self.trial)

    def test_armed_request_and_quality_are_independent(self):
        prime, bg, appends, reuse = simulate_client(self.root, self.spec, self.trial)
        appends[0]["output_ids"] = [ord("!")] * APPEND_OUTPUT
        appends[0]["output_sha256"] = digest(appends[0]["output_ids"])
        write_rows(self.root, [prime, *bg, *appends, reuse])
        self.assertEqual(validate(self.root, self.spec, self.trial)[-1]["append_correct"], [False, True])
        path = self.root / "event-01" / "armed.json"
        armed = json.loads(path.read_bytes())
        armed["background_requests"][0]["response_id"] = "mismatched"
        path.write_text(json.dumps(armed))
        with self.assertRaisesRegex(ValueError, "armed event 1"):
            validate(self.root, self.spec, self.trial)
