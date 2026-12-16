# SPDX-License-Identifier: Apache-2.0
"""Offline acceptance tests using the G2 SSE fixture and synthetic scheduler/worker records."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from g1_verify import digest
from g2_audit import validate_rows
from g2_verify import verify
from test_g2_audit import capture_rows


def save(path, record):
    path.write_text(json.dumps(record))


def engine_id(row):
    return row["response_id"] + "-0-abc"


def capture_arm(folder, config):
    """Build a two-stream recording with independently specified wire sizes and scheduler rows."""
    mode = folder.name
    split = mode == "C"
    turns = validate_rows(capture_rows(folder, mode), config, mode)
    append = turns["append"]
    state = dict(model="/m", group_id=111, pid=11, visible="9", mode=mode)
    warm = dict(
        **state,
        request=engine_id(turns["prime"]),
        prefix_sha256="a" * 64,
        warm_ms=3,
        tx_bytes=939524096 if split else 0,
        rx_bytes=8 if split else 0,
        calls=29 if split else 0,
        exchange_ms=1 if split else 0,
    )
    worker = dict(
        **state,
        request=engine_id(append),
        peers=[engine_id(r) for r in turns["bg"]],
        prompt_sha256=append["prompt_sha256"],
        suffix_ids_sha256=digest(append["prompt_ids"][-2048:]),
        scheduled=4098,
        counts=[2050 if split else 4098] * 28,
        committed=True,
        warm_pages_match=True,
        kv_checked=split,
        reuse_request=engine_id(turns["reuse"]),
        reuse_hit=12288,
        decode_lengths=[288, 289],
        decode_ids=[31, 32],
        top1=[32, 33, 0],
        vocab_size=32000,
        tx_bytes=234897408 if split else 0,
        rx_bytes=234885120 if split else 0,
        calls=58 if split else 0,
        exchange_ms=1 if split else 0,
        mixed_ms=2 if split else 1,
        teardown_ms=0,
    )
    shadow = [
        dict(
            round=2,
            request_id=append["request_id"],
            reason="candidate",
            step=11,
            local_hit=8192,
            start=8192,
            prompt=12288,
            scheduled=4096,
            block=128,
            generating_peers=2,
            would_owner=2048,
            would_helper=2048,
        ),
        dict(
            round=3,
            request_id=turns["reuse"]["request_id"],
            reason="short",
            step=44,
            local_hit=12288,
            start=12288,
            prompt=12416,
            scheduled=128,
            block=128,
            generating_peers=0,
            would_owner=128,
            would_helper=0,
        ),
    ]
    save(folder / "worker.json", worker)
    save(folder / "warm.json", warm)
    save(folder / "shadow.json", shadow)
    if split:
        helper = dict(model="/m", group_id=222, pid=22, visible="10", helper_model=True)
        save(
            folder / "warm_helper.json",
            dict(
                **helper,
                warm_ms=3,
                request=warm["request"],
                prefix_sha256=warm["prefix_sha256"],
                tx_bytes=8,
                rx_bytes=939524096,
                calls=29,
                exchange_ms=1,
            ),
        )
        save(
            folder / "helper.json",
            dict(
                **helper,
                request=worker["request"],
                prompt_sha256=worker["prompt_sha256"],
                token_sha256=worker["suffix_ids_sha256"],
                counts=[2048] * 28,
                tx_bytes=worker["rx_bytes"],
                rx_bytes=worker["tx_bytes"],
                calls=58,
                forward_ms=3,
                exchange_ms=2,
            ),
        )
    return turns


class TestG2Verify(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.out = Path(tmp.name)
        cfg = dict(seed=19884, background=2, bg_output=64, model="/m", d_device=9, helper_device=10)
        save(self.out / "config.json", cfg)
        self.turns = {m: capture_arm(self.out / m, cfg) for m in ("B1", "C")}

    def check_status(self, status):
        report = verify(self.out)
        self.assertEqual(report["status"], status, report["errors"])
        return report

    def write_rows(self, mode):
        turns = self.turns[mode]
        rows = [*turns["bg"], turns["reuse"], turns["prime"], turns["append"]]
        for row in rows:
            for key in ("prompt", "output"):
                row[key + "_sha256"] = digest(row[key + "_ids"])
        (self.out / mode / "requests.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))

    def test_pass_with_merged_chunks_and_slower_mixed_forward(self):
        report = self.check_status("G2_PASS")
        self.assertEqual(report["errors"], {})
        self.assertEqual(len(report["arms"]["C"]["turns"]), 5)
        self.assertEqual(len(report["contrast"]["pairs"]), 2)
        self.assertTrue(report["metrics"]["B1"]["all_cover_append"])
        self.assertFalse(report["contrast"]["all_single_token_chunks"])
        self.assertIsNone(report["contrast"]["delta_ms"]["bg_append_max_gap_ms"])
        for key in ("prompt_ids", "output_ids", "chunks"):
            self.assertNotIn(key, report["arms"]["C"]["turns"][0])
        json.dumps(report, allow_nan=False)

    def test_require_two_independent_perfect_matchings(self):
        for mode in ("B1", "C"):
            # Row 0 can match either stream, row 1 can only match background 0.
            self.turns[mode]["bg"][1]["output_ids"][33] = 77
            self.write_rows(mode)
        report = self.check_status("G2_PASS")
        path = self.out / "C/worker.json"
        worker = report["arms"]["C"]["worker"]
        save(path, dict(worker, peers=[worker["peers"][0], worker["peers"][0] + "-dup"]))
        self.assertIn("request IDs", self.check_status("G2_FAIL")["errors"]["C"])
        save(path, dict(worker, decode_lengths=[289, 289], decode_ids=[32, 32], top1=[33, 33, 0]))
        self.assertIn("trajectories", self.check_status("G2_FAIL")["errors"]["C"])

    def test_reject_bad_evidence(self):
        for filename, change in (
            ("B1/warm", dict(tx_bytes=1)),
            ("B1/worker", dict(exchange_ms=1)),
            ("C/worker", dict(top1=[32, 33, 55])),
            ("C/worker", dict(decode_lengths=[287, 289], decode_ids=[30, 32], top1=[31, 33, 0])),
            ("C/worker", dict(counts=[2048] * 28)),
            ("C/worker", dict(kv_checked=False)),
            ("C/worker", dict(reuse_hit=8192)),
            ("C/worker", dict(warm_pages_match=False)),
            ("C/warm", dict(request="other")),
            ("C/warm_helper", dict(prefix_sha256="b" * 64)),
            ("C/helper", dict(token_sha256="c" * 64)),
            ("C/helper", dict(calls=57)),
            ("C/helper", dict(pid=12)),
            ("C/helper", dict(rx_bytes=234881024)),
            ("C/shadow", dict(generating_peers=1)),
        ):
            with self.subTest(filename=filename, change=change):
                path = self.out / (filename + ".json")
                original = path.read_text()
                record = json.loads(original)
                item = record[0] if isinstance(record, list) else record
                item.update(change)
                save(path, record)
                report = self.check_status("G2_FAIL")
                self.assertIn(path.parent.name, report["errors"])
                self.assertIsNone(report["contrast"])
                path.write_text(original)
        (self.out / "C/helper.json").unlink()
        self.check_status("G2_FAIL")

    def test_different_warm_history_withholds_delta(self):
        path = self.out / "B1/warm.json"
        save(path, dict(json.loads(path.read_text()), prefix_sha256="b" * 64))
        report = self.check_status("G2_REVIEW")
        self.assertFalse(report["outputs"]["same_warm_prefix"])
        self.assertFalse(report["contrast"]["valid"])
        self.assertIsNone(report["contrast"]["delta_ms"])

    def test_downstream_history_change_is_visible(self):
        self.turns["C"]["append"]["output_ids"][1] = 99
        self.turns["C"]["reuse"]["prompt_ids"][12289] = 99
        self.write_rows("C")
        report = self.check_status("G2_REVIEW")
        self.assertFalse(report["outputs"]["same_prompts"])
        self.assertFalse(report["outputs"]["same_outputs"])
        self.assertEqual([d["position"] for d in report["outputs"]["mismatches"]], [1, 12289])
        self.assertFalse(report["contrast"]["valid"])
        self.assertEqual(report["contrast"]["pairs"], [])
        self.assertIsNone(report["contrast"]["delta_ms"])
