# SPDX-License-Identifier: Apache-2.0
"""Replay one logical 8192-token append under two decoder deployments on CPU."""

import json
import sys
import tempfile
import unittest
from contextlib import ExitStack, redirect_stdout
from copy import deepcopy
from io import StringIO
from pathlib import Path
from statistics import median
from unittest.mock import patch

import g59_inputs
import g526_evidence
import g526_verify
import launch_g5
import review_g526
from g1_verify import digest
from g5_plan import save, trial_dir, trials
from test_g5_verify import _load, _write_rows
from test_g59_inputs import _Characters
from test_g521 import _single_token_streams
from test_g525 import simulate as simulate_long
from test_launch_g1 import SHADOW

READBACK = ("retained_tensors", "checked_tensors", "check_start_ns", "release_start_ns", "check_end_ns")


def _args(out, stage="g526"):
    return [f"--{stage}", "--dry-run", "--model", "/local/qwen", "--exp-dir", str(SHADOW), "--out", str(out)]


class TestG526Launch(unittest.TestCase):
    def test_both_orders_preserve_decoder_budget_and_prefiller(self):
        for stage, chunks in (("g526", 4), ("g527", 2)):
            with self.subTest(stage=stage):
                self._check_launch(stage, chunks)

    def _check_launch(self, stage, chunks):
        threshold = "--long-prefill-token-threshold"
        with tempfile.TemporaryDirectory() as tmp, patch.object(sys, "path", sys.path[:]):
            for flags, order in (([], ["single", "chunked"]), (["--chunks", str(chunks)], ["chunked", "single"])):
                with (
                    patch("signal.signal"),
                    patch.object(launch_g5, "run_deployment", return_value=0) as run,
                    redirect_stdout(StringIO()),
                ):
                    self.assertEqual(launch_g5.main(_args(tmp, stage) + flags), 0)
                configs = [call.args[0] for call in run.call_args_list]
                self.assertEqual([config.out.name for config in configs], order)
                self.assertEqual(len({config.nonce for config in configs}), 2)
                for config in configs:
                    self.assertEqual(config.deployment_order, order)
                    split = config.out.name == "chunked"
                    self.assertEqual(config.chunks, chunks if split else 1)
                    services = launch_g5.services(config)
                    self.assertNotIn(threshold, services["prefiller"][0])
                    self.assertEqual(len(config.devices), 4)
                    for device in config.devices:
                        cmd = services[f"d{device}"][0]
                        self.assertIn("--enable-chunked-prefill", cmd)
                        self.assertIn("--no-async-scheduling", cmd)
                        self.assertEqual(cmd[cmd.index("--max-num-batched-tokens") + 1], "8320")
                        self.assertEqual(cmd.count(threshold), int(split))
                        if split:
                            self.assertEqual(cmd[cmd.index(threshold) + 1], str(8192 // chunks))


def _chunk_receipt(original, header, mixed_ms):
    """Each 512 BF16 rows occupy 56 MiB over 28 layers, plus IDs and the last hidden row."""
    row = deepcopy(original)
    row.update(header)
    rank = row.get("rank", 0)
    rows = header["route"]["shard"] + (0 if rank else 16)
    row["counts"] = [rows] * 28
    row["g55"]["rows"] = rows
    if header["route"]["width"] == 4:
        kv = 56 * 2**20 * (header["route"]["shard"] // 512)
        ids = 8 * header["chunk_size"]
        row["tx_bytes"] = kv + (ids if rank == 0 else 4096 if rank == 3 else 0)
        row["rx_bytes"] = 3 * kv + (ids if rank else 0) + (4096 if rank != 3 else 0)
        row["exchange_ms"] = mixed_ms / 2
        row["g515"].update(ids_exchange_ms=mixed_ms / 8, kv_exchange_ms=mixed_ms / 4, hidden_exchange_ms=mixed_ms / 8)
        if "gathered_sha256" in row["g515"]:
            row["g515"]["gathered_sha256"] = digest([header["chunk_index"]])
    return row


def _step(folder, worker, helpers, append, j, start, span, chunks):
    size = 8192 // chunks
    prefix = 8192 + size * j
    width = worker["width"]
    shard = size // width
    route = dict(worker["route"], suffix=size, shard=shard)
    header = dict(route=route, chunks=chunks, chunk_index=j, chunk_prefix=prefix, chunk_size=size)
    ids = append["prompt_ids"][prefix : prefix + size]
    hashes = [digest(ids[i : i + shard]) for i in range(0, size, shard)]
    mixed = start + j * span
    ready = mixed + 3 * span // 4
    ms = (span // 2) / 1e6
    row = _chunk_receipt(worker, header, ms)
    row.pop("suffix_ids_sha256", None)
    row.update(
        scheduled=size + 16,
        shard=shard,
        shard_hashes=hashes,
        mixed_ms=ms,
        teardown_ms=worker["teardown_ms"] if j + 1 == chunks else 0,
        decode_lengths=[288 + j] * 16,
        decode_ids=[31 + j] * 16,
        # An unused prefill logit may be absent or discarded before the final chunk.
        top1=[32 + j] * 16 + ([append["output_ids"][0]] if j + 1 == chunks else [99] if j == 1 else []),
        g516=dict(
            worker_entry_ns=mixed - span // 8 if j else worker["g516"]["worker_entry_ns"],
            mixed_start_ns=mixed,
            logits_ready_ns=ready,
        ),
    )
    trace = row["g512"]
    if j:
        trace = row["g512"] = {key: trace[key] for key in ("check", "prefix_phase", *READBACK)}
    check = trace["check_start_ns"]
    duration = (trace["check_end_ns"] - check) // chunks
    trace.update(
        check_start_ns=check + j * duration,
        release_start_ns=check + (j + 1) * duration,
        check_end_ns=check + (j + 1) * duration,
    )
    entry = dict(row, g512={k: v for k, v in trace.items() if k not in READBACK})
    folder.mkdir()
    save(folder / "entry.json", entry)
    save(folder / "worker.json", row)
    for name, original in helpers.items():
        helper = _chunk_receipt(original, header, ms)
        helper.update(shard_sha256=hashes[helper["rank"]], prompt_sha256=append["prompt_sha256"])
        save(folder / name, helper)
    return ready


def simulate(root, spec, trial):
    """Use the actual streamed G5 client fixture and fit all mixed forwards inside its append window."""
    simulate_long(root, spec, trial)
    folder = trial_dir(root, trial)
    _single_token_streams(folder)
    worker = _load(folder / "worker.json")
    worker.update(vocab_size=151936)
    chunks = trial["chunks"]
    if chunks == 1:
        save(folder / "worker.json", worker)
        return
    rows = [json.loads(line) for line in (folder / "requests.jsonl").read_text().splitlines()]
    append = next(r for r in rows if r["turn"] == "append")
    helpers = {path.name: _load(path) for path in folder.glob("helper-*.json")}
    for name in ("entry.json", "worker.json", *helpers):
        (folder / name).unlink()
    shadow = _load(folder / "shadow.json")
    size = 8192 // chunks
    shadow[0].update(scheduled=size, reason="partial_or_padded", would_owner=size, would_helper=0)
    save(folder / "shadow.json", shadow)
    start = worker["g516"]["mixed_start_ns"]
    span = (append["first_ns"] - start) // chunks
    ends = [_step(folder / f"chunk-{j}", worker, helpers, append, j, start, span, chunks) for j in range(chunks)]
    for row in rows:
        if row["turn"] == "bg":
            row["chunks"][32 : 32 + chunks - 1] = [[t + 1, 1] for t in ends[:-1]]
    _write_rows(folder, rows)


class TestG526(unittest.TestCase):
    stage = "g526"
    chunks = 4
    order = ["single", "chunked"]

    @classmethod
    def setUpClass(cls):
        stack = ExitStack()
        cls.addClassCleanup(stack.close)
        cls.root = Path(stack.enter_context(tempfile.TemporaryDirectory()))
        tokenizer = _Characters.from_file("/local/qwen/tokenizer.json")
        tokenizer.no_padding()
        tokenizer.no_truncation()
        stack.enter_context(patch.object(g59_inputs, "_tokenizer", return_value=tokenizer))
        stack.enter_context(patch.object(g59_inputs, "score", return_value=True))
        cls.specs = {}
        for name in cls.order:
            count = cls.chunks if name == "chunked" else 1
            root = cls.root / name
            root.mkdir()
            with patch.object(sys, "path", sys.path[:]):
                parsed = launch_g5.parse([*_args(root, cls.stage), "--chunks", str(count)])
                parsed.deployment_order = cls.order
                save(root / "plan.json", vars(parsed))
                save(root / "commands.json", launch_g5.services(parsed))
            cls.specs[name] = spec = _load(root / "plan.json")
            for trial in trials(spec):
                simulate(root, spec, trial)
        cls.report = g526_verify.verify(cls.root)

    def test_one_client_append_and_two_decoder_schedules(self):
        result = self.report
        self.assertEqual(result["deployment_order"], self.order)
        self.assertEqual((result["status"], result["trials"]), (f"{self.stage.upper()}_PASS", 214))
        for name, count in (("single", 1), ("chunked", self.chunks)):
            dep = result["deployments"][name]
            self.assertEqual((dep["trials"], dep["pcp_trials"], dep["drain_trials"]), (107, 81, 1))
            self.assertEqual((dep["warmup_trials"], dep["timing_trials"], dep["audit_trials"]), (10, 72, 24))
            self.assertEqual(len(dep["cases"]), 12)
            spec = self.specs[name]
            self.assertEqual(spec["budget"], 8320)
            self.assertEqual(spec["long_prefill_token_threshold"], 8192 // count if count > 1 else 0)
            for owner, base in ((7, 19886), (4, 19920)):
                cases = [case for case in dep["cases"] if case["owner"] == owner]
                self.assertEqual({case["seed"] for case in cases}, set(range(base + 1, base + 7)))
                for turn in ("append", "reuse"):
                    self.assertEqual({case["record_steps"][turn] for case in cases}, set(range(count)))
                    ranks = {case["shards"]["early1"][turn] for case in cases}
                    self.assertEqual(ranks, {1: {0, 1, 2, 3}, 2: {1, 3}, 4: {2}}[count])
            for case in dep["cases"]:
                self.assertEqual(case["suffix"], 8192)
                for slot, arm in case["arms"].items():
                    steps = arm["steps"]
                    size = 8192 // count
                    width = 1 if slot.startswith("native") else 4
                    self.assertEqual(len(steps), count)
                    for j, step in enumerate(steps):
                        self.assertEqual((step["prefix"], step["tokens"]), (8192 + j * size, size))
                        self.assertEqual(step["shard"], size // width)
                        self.assertEqual(step["kv_calls"], 28 if width == 4 else 0)
                        self.assertEqual(step["owner_rows"], 16 + size // width)
                        self.assertEqual(step["helper_rows"], [size // width] * (width - 1))
                        self.assertEqual(step["checked_tensors"], 56 if slot.startswith("audit") else 0)
                    timing = arm["timing"]
                    self.assertAlmostEqual(timing["mixed_ms"], sum(s["mixed_ms"] for s in steps))
                    self.assertEqual(arm["aligned_streams"], 16)
                    excess = sum(s["mean_gap_ms"] - timing["bg_pre16_ms"] for s in steps)
                    self.assertAlmostEqual(timing["mixed_gap_excess_ms"], excess)
                    self.assertAlmostEqual(timing["mixed_tpot_excess_ms"], excess / 127)
            for comparison in ("native_vs_late", "native_vs_early", "early_vs_late"):
                self.assertEqual(dep["timing"][comparison]["bg_tpot_mean_ms"]["n"], 12)

    def test_pair_by_owner_and_seed_not_individual_repeats(self):
        deployments = self.report["deployments"]
        for method in ("native", "early", "late"):
            for metric in (
                "mixed_ms",
                "bg_append_max_gap_ms",
                "bg_tpot_mean_ms",
                "full_adjusted_tpot_ms",
                "append_ttft_ms",
                "prefix_budget_ms",
            ):
                values = {}
                for name, deployment in deployments.items():
                    values[name] = {
                        (row["owner"], row["seed"]): sum(row["arms"][f"{method}{i}"]["timing"][metric] for i in (1, 2))
                        / 2
                        for row in deployment["cases"]
                    }
                a, b = values["single"], values["chunked"]
                self.assertEqual(a.keys(), b.keys())
                measured = self.report["timing"][method][metric]
                self.assertEqual(measured["n"], 12)
                self.assertAlmostEqual(measured["median_delta"], median(b[key] - a[key] for key in a))

    def test_review_separates_exchange_and_follows_background(self):
        report = deepcopy(self.report)
        row = report["paired"][0]
        row["comparisons"]["early1"].update(
            same_outputs=False,
            first_changes=[dict(turn="bg", index=8, position=33)],
            background_changes=[dict(stream=8, first=33, left="at", right="at")],
            changes=[dict(turn="bg", index=8, first=33, different=94)],
        )
        result = review_g526.review(report)
        self.assertEqual(result["aligned_groups"], 12)
        self.assertEqual(result["background_focus"][0]["different"], 94)
        self.assertEqual(result["background_focus"][0]["deployment"], "paired")
        stats = result["early_chunked_minus_single"]
        parts = ("exchange_ms", "mixed_excluding_exchange_ms", "outside_mixed_ms")
        self.assertAlmostEqual(stats["append_ttft_ms"]["mean_delta"], sum(stats[k]["mean_delta"] for k in parts))
        self.assertAlmostEqual(result["extra_per_step_ms"], stats["mixed_gap_excess_ms"]["median_delta"] / self.chunks)
        row["seed"] += 100
        with self.assertRaises(ValueError):
            review_g526.review(report)

    def test_reject_stale_chunk_receipts(self):
        root = self.root / "chunked"
        spec = self.specs["chunked"]
        trial = next(t for t in trials(spec) if t["slot"] == "audit_late")
        folder = trial_dir(root, trial)
        peer = _load(folder / "open.json")["route"]["order"][1]
        prior = _load(folder / "chunk-0" / "worker.json")
        audit = _load(folder / "chunk-1" / "worker.json")["g512"]
        last = f"chunk-{self.chunks - 1}"
        before = f"chunk-{self.chunks - 2}"
        for name, edits in (
            ("chunk-1/worker", dict(chunk_prefix=8192)),
            ("chunk-1/worker", dict(scheduled=8208)),
            (f"{before}/worker", dict(teardown_ms=1)),
            ("chunk-1/worker", dict(g512=prior["g512"])),
            ("chunk-1/worker", dict(g512=dict(audit, checked_tensors=0))),
            ("chunk-1/worker", dict(g516=prior["g516"])),
            (f"{last}/worker", dict(decode_lengths=[288] * 16)),
            (f"{before}/worker", dict(top1=[77] * 16)),
            (f"{before}/worker", dict(kv_checked=False)),
            (f"{last}/worker", dict(reuse_hit=8192 + 8192 // self.chunks)),
            (f"{last}/worker", dict(top1=[35] * 16)),
            (f"{before}/helper-{peer}", dict(shard_sha256="0" * 64)),
            (f"{last}/helper-{peer}", dict(counts=[2048] * 28)),
        ):
            path = folder / f"{name}.json"
            original = path.read_bytes()
            try:
                save(path, dict(json.loads(original), **edits))
                with self.subTest(name=name, field=next(iter(edits))), self.assertRaises(ValueError):
                    g526_evidence.verify_trial(root, spec, trial)
            finally:
                path.write_bytes(original)

    def test_reject_mismatched_experiment(self):
        other = "g527" if self.stage == "g526" else "g526"
        other_count = 2 if self.chunks == 4 else 4
        with self.assertRaises(ValueError):
            trials(dict(self.specs["chunked"], chunks=other_count, long_prefill_token_threshold=8192 // other_count))
        path = self.root / "single" / "plan.json"
        original = path.read_bytes()
        try:
            save(path, dict(self.specs["single"], **{other: True, self.stage: False}))
            with self.assertRaises(ValueError):
                g526_verify._plans(self.root)
        finally:
            path.write_bytes(original)

    def test_reject_wrong_schedule_or_shadow(self):
        root = self.root / "chunked"
        spec = self.specs["chunked"]
        with self.assertRaises(ValueError):
            trials(dict(spec, long_prefill_token_threshold=0))
        trial = trials(spec)[0]
        path = trial_dir(root, trial) / "shadow.json"
        original = path.read_bytes()
        try:
            shadow = json.loads(original)
            shadow[0].update(reason="candidate", scheduled=8192, would_owner=4096, would_helper=4096)
            save(path, shadow)
            with self.assertRaises(ValueError):
                g526_evidence.verify_trial(root, spec, trial)
        finally:
            path.write_bytes(original)


class TestG527(TestG526):
    stage = "g527"
    chunks = 2
    order = ["chunked", "single"]
