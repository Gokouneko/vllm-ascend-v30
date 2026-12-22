# SPDX-License-Identifier: Apache-2.0
"""Run a two-length, two-concurrency resident sweep through the client and G3 audit on CPU."""

from __future__ import annotations

import asyncio
import io
import json
import subprocess
import sys
import tempfile
import unittest
from contextlib import asynccontextmanager, redirect_stdout
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import launch_g1
import launch_g3
from g1_verify import digest
from g3_plan import suite_trials, trials
from g3_verify import Audit, verify
from g22_plan import cache_salt, trial_dir
from test_g2_verify import save
from test_g3_sizes import _http_client, capture_arm
from test_g22_verify import make_trial, read
from test_launch_g1 import SHADOW


async def _single_tokens(response):
    """Emit one token per mock SSE event before the real client timestamps it."""
    async for line in response.aiter_lines():
        if line == "data: [DONE]":
            yield line
            return
        event = json.loads(line[6:])
        choice = event["choices"][0]
        for token in choice["token_ids"]:
            choice["token_ids"] = [token]
            yield "data: " + json.dumps(event)


def _streaming_client(suffix):
    @asynccontextmanager
    async def client(**kwargs):
        async with _http_client(suffix)(**kwargs) as session:

            @asynccontextmanager
            async def stream(*args, **options):
                async with session.stream(*args, **options) as response:
                    yield SimpleNamespace(
                        status_code=response.status_code, aiter_lines=partial(_single_tokens, response)
                    )

            yield SimpleNamespace(stream=stream)

    return client


def _close_link(root, sequence, last):
    split = [trial_dir(root, t) for t in sequence if read(trial_dir(root, t) / "worker.json")["mode"] == "C"]
    request = read(split[0] / "warm.json")["request"]
    reuse = read(trial_dir(root, sequence[-1]) / "worker.json")["reuse_request"]
    save(root / "release.json", dict(request=request, reuse_request=reuse))
    start = last["reuse"]["send_ns"]
    for key, warm in (("worker", split[0] / "warm.json"), ("helper", root / "warm_helper.json")):
        records = [read(warm), *(read(folder / f"{key}.json") for folder in split)]
        total = {k: records[0][k] for k in ("pid", "group_id", "model", "visible", "prefix_sha256")}
        for field in ("calls", "tx_bytes", "rx_bytes", "exchange_ms"):
            total[field] = sum(row[field] for row in records)
        total.update(
            request=request,
            release_request=reuse,
            teardown_ms=1e-6,
            teardown_start_ns=start,
            teardown_end_ns=start + 1,
        )
        save(root / f"{key}.json", total)


class FourArmFixture(unittest.TestCase):
    def _resident(self, args, mode, *, worker_cls, prepare, workload, shadow):
        import run

        self.assertEqual(worker_cls, "g22_worker.G22Worker")
        self.root = args.out / mode
        self.root.mkdir()
        run.save(args.out / "config.json", vars(args))
        prepare(args, mode, self.root)
        self.plan = read(self.root / "g22.json")
        self.sequence = suite_trials(self.plan)
        asyncio.run(workload(args, mode, self.root))
        _close_link(self.root, self.sequence, self.last)

    async def _benchmark(self, args, mode, folder, **kw):
        t = read(self.root / "current.json")
        self.assertEqual(kw["cache_salt"], cache_salt(self.plan["nonce"], t["index"]))
        if t["index"] and t["index"] % 4 == 0:
            self.assertEqual(read(args.out / "partial.json")["trials_completed"], t["index"])
        self.last = await asyncio.to_thread(
            make_trial,
            self.root,
            dict(vars(args), model=str(args.model)),
            self.plan,
            t,
            capture=partial(capture_arm, suffix=kw["suffix"]),
        )
        self.receipts(folder, t)
        return self.last

    def check_checkpoint(self, cells, checkpoint):
        self.assertEqual(cells, checkpoint)

    @patch("test_g3_sizes._http_client", _streaming_client)
    def run_review(self, launch, receipts):
        self.receipts = receipts
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        model = Path(tmp.name).resolve()
        (model / "config.json").write_text("{}")
        out = model / "run"
        with (
            patch.object(launch_g1.shutil, "which", return_value="vllm"),
            patch.object(launch_g1, "preflight"),
            patch.object(launch_g1, "run_mode", side_effect=self._resident),
            patch.object(launch_g3, "g2_client", SimpleNamespace(benchmark=self._benchmark)),
            patch.object(launch_g3.launch_g22, "_collect"),
            redirect_stdout(io.StringIO()),
            self.assertRaises(SystemExit) as status,
        ):
            launch(["--exp-dir", str(SHADOW), "--model", str(model), "--helper-device", "10", "--out", str(out)])
        self.assertEqual(status.exception.code, 1)
        report = read(out / "report.json")
        self.assertEqual(report["status"], self.expected_status, report.get("error") or report.get("errors"))
        self.check_checkpoint(report["cells"], read(out / "partial.json")["cells"])
        self.assertFalse((out / "SUCCESS").exists())
        return out, report


class TestG3Verify(unittest.TestCase):
    @classmethod
    @patch("test_g3_sizes._http_client", _streaming_client)
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.out = Path(tmp.name)
        cls.root = cls.out / "C"
        cls.root.mkdir()
        sweep = dict(model="/m", lengths=[1024, 4096], backgrounds=[1, 2], pairs=2)
        plan = dict(**sweep, port=29587, g3=True, nonce="3" * 32)
        cfg = dict(**sweep, seed=19884, bg_output=96, d_device=9, helper_device=10, link_port=29587)
        save(cls.out / "config.json", cfg)
        save(cls.root / "g22.json", plan)
        cls.sequence = trials(plan)
        for trial in cls.sequence:
            config = dict(cfg, background=trial["background"])
            capture = partial(capture_arm, suffix=trial["suffix"])
            turns = make_trial(cls.root, config, plan, trial, capture=capture)
        _close_link(cls.root, cls.sequence, turns)

    def test_incremental_and_offline_sweep(self):
        audit = Audit(self.out)
        with self.assertRaisesRegex(ValueError, "order"):
            audit.add(self.sequence[1])
        for trial in self.sequence[:7]:
            audit.add(trial)
        partial_report = audit.report()
        self.assertEqual(partial_report["status"], "G3_PARTIAL")
        self.assertEqual(partial_report["trials_completed"], 7)
        self.assertEqual(len(partial_report["cells"]), 1)
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            audit.finish()
        for trial in self.sequence[7:]:
            audit.add(trial)
        report = audit.finish()
        self.assertEqual(report["status"], "G3_PASS", report["errors"])
        self.assertEqual(verify(self.out), report)
        self.assertEqual(report["trials_completed"], 24)
        self.assertEqual(report["link"]["calls"], 29 + 12 * 58)
        self.assertEqual(report["link"]["prefix_transfers"], 1)
        self.assertEqual(report["link"]["splits"], 12)
        self.assertEqual(
            [(c["suffix"], c["background"]) for c in report["cells"]],
            [(1024, 1), (1024, 2), (4096, 1), (4096, 2)],
        )
        for cell in report["cells"]:
            self.assertEqual(cell["pair_orders"], ["B1_C", "C_B1"])
            self.assertEqual(cell["summary"]["bg_first32_gap_ms"]["valid_pairs"], 2)
            n, size = cell["background"], cell["suffix"]
            self.assertEqual(cell["tokens_before_send_range"], [32, 32])
            self.assertEqual(cell["reuse_hit"], 8192 + size)
            self.assertEqual(cell["rows_per_layer"]["B1"], dict(d=n + size, h=0))
            self.assertEqual(cell["rows_per_layer"]["C"], dict(d=n + size // 2, h=size // 2))
            self.assertEqual(cell["step_timing"]["valid_pairs"], 2)
            self.assertEqual([t["pair"] for t in cell["step_timing"]["measured"]], [1, 1, 2, 2])

    def test_existing_directory_offline_replay(self):
        script = Path(__file__).resolve().with_name("g3_verify.py")
        output = subprocess.check_output([sys.executable, "-S", str(script), str(self.out)], text=True)
        self.assertEqual(json.loads(output), verify(self.out))
        self.assertFalse((self.out / "report.json").exists())
        for key in ("prompt_ids", "output_ids", "request_id", "cache_salt", "mixed_start_ns"):
            self.assertNotIn(key, output)

    def _change_requests(self, index, edit):
        path = trial_dir(self.root, self.sequence[index]) / "requests.jsonl"
        original = path.read_text()
        self.addCleanup(path.write_text, original)
        rows = [json.loads(line) for line in original.splitlines()]
        edit(rows)
        path.write_text("".join(json.dumps(row) + "\n" for row in rows))
        result = verify(self.out)
        self.assertEqual(result["status"], "G3_REVIEW", result["errors"])
        return result["cells"]

    def test_greedy_difference_suppresses_only_one_cell(self):
        def change_reuse(rows):
            rows[-1]["output_ids"][-1] += 1
            rows[-1]["output_sha256"] = digest(rows[-1]["output_ids"])

        cells = self._change_requests(11, change_reuse)
        self.assertEqual([c["status"] for c in cells], ["OK", "REVIEW", "OK", "OK"])
        self.assertNotIn("summary", cells[1])
        self.assertNotIn("step_timing", cells[1])
        self.assertEqual(cells[1]["mismatches"][0]["trial"], 11)
        self.assertEqual(cells[1]["mismatches"][0]["turn"], "reuse")

    def test_merged_events_invalidate_one_pair(self):
        def merge_background(rows):
            chunks = rows[1]["chunks"]
            chunks[:2] = [[chunks[0][0], 2]]

        cells = self._change_requests(15, merge_background)
        self.assertEqual([c["status"] for c in cells], ["OK", "OK", "INCOMPLETE", "OK"])
        self.assertEqual(cells[2]["summary"]["bg_first32_gap_ms"]["valid_pairs"], 1)
        self.assertIsNone(cells[2]["summary"]["bg_first32_gap_ms"]["median_ms"])
        self.assertEqual(cells[2]["step_timing"]["valid_pairs"], 1)
        self.assertIsNone(cells[2]["step_timing"]["median_delta_ms"])

    def test_reject_wrong_shape_or_link_counts(self):
        for name, changes, stage in (
            ("warm_helper", dict(rehearsal_counts=[2048] * 28), "trial-0"),
            ("01/B1/worker", dict(cell=1), "trial-1"),
            ("03/C/worker", dict(suffix=4096), "trial-3"),
            ("06/C/helper", dict(counts=[2048] * 28), "trial-6"),
            ("helper", dict(calls=724), "lifetime"),
            ("worker", dict(tx_bytes=939524096 + 12 * 234897408), "lifetime"),
        ):
            with self.subTest(name=name):
                path = self.root / f"{name}.json"
                original = read(path)
                try:
                    save(path, {**original, **changes})
                    result = verify(self.out)
                    self.assertEqual(result["status"], "G3_FAIL")
                    self.assertIn(stage, result["errors"])
                finally:
                    save(path, original)
