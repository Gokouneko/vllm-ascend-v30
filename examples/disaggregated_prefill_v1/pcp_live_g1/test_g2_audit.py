# SPDX-License-Identifier: Apache-2.0
"""Audit successful interleaved G2 client streams and reject stale or inconsistent evidence."""

from __future__ import annotations

import asyncio
import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from g1_verify import digest
from g2_audit import compare_rows, validate_rows
from g2_client import turns
from test_g2_client import Streams
from test_launch_g1 import SHADOW


def capture_rows(folder, mode, seed=19884):
    """Run the G2 client over the existing CPU SSE fixture, then return rows in completion order."""
    folder.mkdir(exist_ok=True, parents=True)
    config = SimpleNamespace(
        background=2, bg_output=64, timeout=2, model="/m", link_port=29587, seed=seed, served_name="qwen"
    )

    async def run():
        await turns(config, mode, folder, Streams(folder))

    with patch.object(sys, "path", [str(SHADOW), *sys.path]), redirect_stdout(io.StringIO()):
        asyncio.run(run())
    return [json.loads(line) for line in (folder / "requests.jsonl").read_text().splitlines()]


class TestClientAudit(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.config = dict(background=2, bg_output=64, seed=19884)
        self.rows = capture_rows(self.root / "B1", "B1")

    def test_compare_by_turn_and_index(self):
        b1 = validate_rows(self.rows[::-1], self.config, "B1")
        split = capture_rows(self.root / "C", "C")
        c = validate_rows(split, self.config, "C")
        self.assertEqual(compare_rows(b1, c), dict(same_prompts=True, same_outputs=True, mismatches=[]))
        c["append"]["output_ids"][2:4] = [123, 124]
        c["append"]["output_sha256"] = digest(c["append"]["output_ids"])
        c["reuse"]["prompt_ids"][12290:12292] = [123, 124]
        c["reuse"]["prompt_sha256"] = digest(c["reuse"]["prompt_ids"])
        bg = c["bg"][1]
        bg["output_ids"][-1] = 999
        bg["output_sha256"] = digest(bg["output_ids"])
        result = compare_rows(b1, validate_rows(split, self.config, "C"))
        self.assertFalse(result["same_prompts"] or result["same_outputs"])
        self.assertEqual(
            result["mismatches"],
            [
                dict(turn="append", index=0, field="output_ids", position=2, B1=2, C=123),
                dict(turn="reuse", index=0, field="prompt_ids", position=12290, B1=2, C=123),
                dict(turn="bg", index=1, field="output_ids", position=63, B1=63, C=999),
            ],
        )

    def test_bad_client_evidence(self):
        target = validate_rows(self.rows, self.config, "B1")
        for turn, edit in (
            ("prime", dict(output_sha256="bad")),
            ("reuse", dict(round=2)),
            ("append", dict(final_route="pd", admission_fallback=True)),
            ("append", dict(response_id=target["prime"]["response_id"])),
            ("bg", dict(session=target["prime"]["session"])),
            ("bg", dict(index=1)),
            ("bg", dict(n_tokens=63)),
            ("bg", dict(last_ns=0)),
            ("bg", dict(proxy_metrics=dict(target["bg"][0]["proxy_metrics"], decoder_owner="D2"))),
        ):
            rows = deepcopy(self.rows)
            row = next(r for r in rows if r["turn"] == turn and r["index"] == 0)
            row.update(edit)
            with self.subTest(turn=turn, edit=edit), self.assertRaises(ValueError):
                validate_rows(rows, self.config, "B1")

    def test_seed_history_and_readiness(self):
        for turn, pos in (("append", 8170), ("bg", 10), ("reuse", 12300)):
            rows = deepcopy(self.rows)
            row = next(r for r in rows if r["turn"] == turn)
            row["prompt_ids"][pos] += 1
            row["prompt_sha256"] = digest(row["prompt_ids"])
            with self.subTest(turn=turn), self.assertRaisesRegex(ValueError, "prompt"):
                validate_rows(rows, self.config, "B1")
        bg = next(r for r in self.rows if r["turn"] == "bg")
        bg["chunks"][1][0] = next(r["send_ns"] for r in self.rows if r["turn"] == "append")
        with self.assertRaisesRegex(ValueError, "Background"):
            validate_rows(self.rows, self.config, "B1")
