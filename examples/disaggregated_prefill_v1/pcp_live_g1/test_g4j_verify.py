# SPDX-License-Identifier: Apache-2.0
"""Replay complete CPU fixtures with the original streamed requests and per-step G4F receipts."""

from __future__ import annotations

import json
import tempfile
import unittest
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import g4j_plan
from g1_verify import LAYERS, digest
from g2_verify import mixed_traffic
from g4j_verify import verify
from g22_plan import trial_dir
from test_g2_verify import save
from test_g4 import _capture
from test_g4f import _receipts
from test_g22_verify import make_trial, read


def _trial(root, cfg, plan, t):
    folder = trial_dir(root, t)
    chunks, n = t["chunks"], t["background"]
    size = t["suffix"] // chunks
    physical = dict(t, suffix=size)
    turns = make_trial(
        root,
        dict(cfg, background=n, g4c_stream=t["g4c_stream"]),
        plan,
        physical,
        capture=partial(_capture, t, t["mode"]),
    )
    if chunks == 2:
        shadow = read(folder / "shadow.json")
        shadow[0].update(scheduled=size, would_owner=size, would_helper=0, reason="partial_or_padded")
        save(folder / "shadow.json", shadow)
    split = t["mode"] == "C"
    original = read(folder / "worker.json")
    calls, tx, rx = mixed_traffic(size)
    for j in range(chunks):
        step = g4j_plan.chunk_dir(root, t, j)
        step.mkdir()
        prefix = 8192 + j * size
        info = dict(chunks=chunks, chunk_index=j, chunk_size=size, chunk_prefix=prefix)
        upper = digest(turns["append"]["prompt_ids"][prefix + size // 2 : prefix + size])
        worker = dict(
            original,
            **info,
            g4j=True,
            scheduled=n + size,
            suffix_ids_sha256=upper,
            decode_lengths=[288 + j] * n,
            decode_ids=[31 + j] * n,
            top1=[32 + j] * n + ([0] if j == chunks - 1 else [987] if split else []),
            counts=[n + (size // 2 if split else size)] * LAYERS,
        )
        if split:
            worker.update(calls=calls, tx_bytes=tx, rx_bytes=rx)
            helper = read(folder / "helper.json")
            helper.update(
                **info, calls=calls, tx_bytes=rx, rx_bytes=tx, token_sha256=upper, counts=[size // 2] * LAYERS
            )
            save(step / "helper.json", helper)
        save(step / "worker.json", worker)
        _receipts(step, physical, turns, None)
        worker = read(step / "worker.json")
        worker["mixed_ms"] /= chunks
        worker["mixed_start_ns"] += j * round(worker["mixed_ms"] * 1e6)
        save(step / "worker.json", worker)
        save(step / "entry.json", dict(worker, committed=False, counts=[], kv_checked=False))
    marker = dict(request=original["request"], trial_index=t["index"], chunks=chunks)
    save(folder / "worker.json", marker)
    if split:
        save(folder / "helper.json", marker)
    return turns["reuse"]["send_ns"], original["reuse_request"]


def _deploy(out, name, chunks, only):
    root = out / name / "C"
    root.mkdir(parents=True)
    cfg = dict(
        experiment="G4J",
        seed=19884,
        bg_output=128,
        pairs=8,
        lengths=[4096],
        backgrounds=g4j_plan.backgrounds(chunks),
        chunks=chunks,
        deployment=name,
        only=only,
        long_prefill_token_threshold=2048 if chunks == 2 else 0,
        model="/private/model",
        d_device=3,
        helper_device=4,
        link_port=28700,
    )
    plan = g4j_plan.plan(SimpleNamespace(**cfg), chunks)
    save(root.parent / "config.json", cfg)
    save(root / "g22.json", plan)
    splits = []
    for t in g4j_plan.trials(plan):
        start, reuse = _trial(root, cfg, plan, t)
        if t["mode"] == "C":
            splits.extend(g4j_plan.chunk_dir(root, t, j) for j in range(chunks))
    request = read(root / "warm_helper.json")["request"]
    save(root / "release.json", dict(request=request, reuse_request=reuse))
    for key, warm in (("worker", "00/C/warm.json"), ("helper", "warm_helper.json")):
        records = [read(root / warm), *(read(step / f"{key}.json") for step in splits)]
        total = {k: records[0][k] for k in ("pid", "group_id", "model", "visible", "prefix_sha256")}
        for field in ("calls", "tx_bytes", "rx_bytes", "exchange_ms"):
            total[field] = sum(record[field] for record in records)
        total.update(
            request=request, release_request=reuse, teardown_ms=1e-6, teardown_start_ns=start, teardown_end_ns=start + 1
        )
        save(root / f"{key}.json", total)
    return root


class TestG4JVerify(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.out = Path(temp.name)

    def test_full_plan_and_missing_deployment(self):
        _deploy(self.out, "single", 1, "both")
        self.assertEqual(verify(self.out)["status"], "G4J_FAIL")
        root = _deploy(self.out, "chunked", 2, "both")
        # Only the second step changes runner order. A three-cycle distinguishes it from its inverse.
        path = root / "00/C/chunk-1/worker.json"
        worker = read(path)
        order = worker["g4"]["order"]
        order[:3] = order[1:3] + order[:1]
        save(path, worker)
        result = verify(self.out)
        self.assertEqual(result["status"], "G4J_PASS", result)
        self.assertEqual(len(result["comparisons"]), 5)
        self.assertEqual([d["trials"] for d in result["deployments"].values()], [36, 18])
        for value in result["deployments"].values():
            self.assertEqual((value["steps"], value["splits"], value["calls"]), (36, 18, 29 + 18 * 58))
        sample = result["cells"][-1]["samples"][0]
        self.assertEqual(sample["positions"], [[32] * 16, [33] * 16])
        self.assertEqual(sample["slots"], [list(range(16)), [2, 0, 1, *range(3, 16)]])
        self.assertNotRegex(json.dumps(result, allow_nan=False), "sha256|prompt_ids|output_ids|request|/private/")

    def test_changed_output_needs_review_but_keeps_all_pairs(self):
        root = _deploy(self.out, "chunked", 2, "chunked")
        path = root / "02/C/requests.jsonl"
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        rows[-1]["output_ids"][-1] += 1
        rows[-1]["output_sha256"] = digest(rows[-1]["output_ids"])
        path.write_text("".join(json.dumps(row) + "\n" for row in rows))
        report = verify(self.out)
        self.assertEqual(report["status"], "G4J_REVIEW", report)
        comparison = report["comparisons"]["chunked_16_B1_vs_C"]
        self.assertEqual(comparison["all"]["pairs"], 8)
        self.assertEqual(comparison["matched"]["pairs"], 7)
        self.assertEqual(comparison["target_output_changes"], 1)

    def test_reject_inconsistent_receipts(self):
        root = _deploy(self.out, "chunked", 2, "chunked")
        self.assertEqual(verify(self.out)["status"], "G4J_PASS")
        for key, changes in (
            ("warm_helper", dict(rehearsal_counts=[2048] * LAYERS)),
            ("00/C/worker", dict(request="/private/request")),
            ("00/C/helper", dict(chunks=1)),
            ("00/C/chunk-0/worker", dict(top1=[31] * 16)),
            ("00/C/chunk-1/worker", dict(top1=[33] * 16 + [2])),
            ("00/C/chunk-1/worker", dict(reuse_hit=10240)),
            ("00/C/chunk-1/worker", dict(mixed_start_ns=3)),
            ("00/C/chunk-1/entry", dict(chunk_prefix=8192)),
            ("00/C/chunk-0/entry", dict(suffix_ids_sha256="f" * 64)),
            ("00/C/chunk-0/helper", dict(token_sha256="0" * 64)),
            ("00/C/chunk-1/helper", dict(broadcasts={})),
            ("00/C/chunk-1/helper", dict(projection_probe={})),
            ("00/C/chunk-1/helper", dict(pid=80)),
            ("00/C/chunk-1/worker", dict(g4f_arm="R")),
            ("01/B1/chunk-0/worker", dict(calls=1)),
            ("01/B1/chunk-1/worker", dict(counts=[4112] * LAYERS)),
            ("worker", dict(tx_bytes=0)),
            ("helper", dict(calls=29 + 9 * 58)),
        ):
            with self.subTest(key=key, fields=list(changes)):
                path = root / f"{key}.json"
                prior = read(path)
                save(path, dict(prior, **changes))
                report = verify(self.out)
                self.assertEqual(report["status"], "G4J_FAIL", report)
                self.assertNotRegex(json.dumps(report), "request|/private/|sha256")
                save(path, prior)

    def test_skipped_position_and_duplicate_admission_fail(self):
        root = _deploy(self.out, "chunked", 2, "chunked")
        step = root / "00/C/chunk-1"
        for key in ("worker", "entry"):
            path = step / f"{key}.json"
            # This is a valid trajectory in isolation, but the first mixed output was at position 32.
            save(path, dict(read(path), decode_lengths=[290] * 16, decode_ids=[33] * 16, top1=[34] * 16 + [0]))
        self.assertEqual(verify(self.out)["status"], "G4J_FAIL")
        for key in ("worker", "entry"):
            path = step / f"{key}.json"
            save(path, dict(read(path), decode_lengths=[289] * 16, decode_ids=[32] * 16, top1=[33] * 16 + [0]))
        path = root / "00/C/shadow.json"
        shadow = read(path)
        save(path, [shadow[0], *shadow])
        self.assertEqual(verify(self.out)["status"], "G4J_FAIL")
        save(path, shadow)
        (step / "helper.json").rename(step / "missing.json")
        self.assertEqual(verify(self.out)["status"], "G4J_FAIL")
