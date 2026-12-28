# SPDX-License-Identifier: Apache-2.0
"""Replay the complete three-arm schedule with simulated response streams and worker evidence."""

import sys
import tempfile
import unittest
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import g5_verify
import g59_inputs
import g534_verify
from g1_verify import digest
from g5_plan import details, save, topology, trial_dir, trials, wake_id, wake_prompt
from g514_verify import PREFIX_BYTES
from test_g5_verify import _load
from test_g59_inputs import _Characters
from test_g520 import simulate
from test_g521 import _single_token_streams
from test_g531 import _parse
from test_g534_plan import FLAGS


def _standby(folder, spec, t):
    worker, warm = (_load(folder / f"{name}.json") for name in ("worker", "warm"))
    path = folder / "prepare"
    path.mkdir()
    route = topology(spec).route(t["owner"], t["suffix"])
    opts = dict(prepare_only=True, prefix_method="packed", prefix_audit=False, hot_method="gather", poll_ms=1)
    prime = warm["request"]
    save(path / "open.json", dict(**opts, request=prime, route=details(route)))
    save(path / "warm.json", dict(warm, **opts))
    start, end = (worker["g512"][k] for k in ("warm_start_ns", "warm_end_ns"))
    part = (end - start) / 1e7
    for rank, device in enumerate(route.order):
        state = dict(**opts, model=spec["model"], visible=str(device), pid=50 + device, group_id=200 + device)
        info = dict(
            method="packed",
            data_calls=7,
            data_bytes=PREFIX_BYTES,
            runs=0 if rank else 1,
            verified_layers=0,
            first_collective_ms=part / 8,
            collective_ms=part / 2,
        )
        record = dict(
            **state,
            route=details(route),
            rank=rank,
            prime_request=prime,
            request=worker["request"],
            prefix_sha256=None,
            transport=info,
            warm_calls=10,
            calls=0,
            tx_bytes=0,
            rx_bytes=0,
            exchange_ms=0,
            g510=dict(variant="resident", created_trial=1, reused=True, closed=False, setup_ms=0, release_ms=0),
        )
        if rank:
            rid = wake_id(spec, t, device)
            hashed = digest(wake_prompt(rid))
            save(
                path / f"wake-{device}.json",
                dict(request_id=rid, response_id=rid, n_tokens=8, final_route="pd", prompt_sha256=hashed),
            )
            save(
                path / f"join-{device}.json",
                dict(**state, route=details(route), local_request=rid, wake_prompt_sha256=hashed),
            )
            save(path / f"warm-{device}.json", dict(**opts, request=prime, prefix_sha256=None, transport=info))
            record.update(retained_layers=28, wait_start_ns=end, entry_seen_ns=worker["g516"]["worker_entry_ns"] + 1)
            save(path / f"helper-{device}.json", record)
        else:
            info["peer_wait_ms"] = part / 10
            prefix = dict(prefix_gather_ms=part, prefix_broadcast_ms=part, prefix_hash_ms=0, prefix_ack_ms=part)
            record.update(warm_start_ns=start, warm_end_ns=end, prefix=prefix)
            save(path / "worker.json", record)


class TestG534Verify(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        stack = ExitStack()
        cls.addClassCleanup(stack.close)
        cls.root = Path(stack.enter_context(tempfile.TemporaryDirectory()))
        with patch.object(sys, "path", sys.path[:]):
            save(cls.root / "plan.json", vars(_parse(cls.root, *FLAGS)))
        cls.spec = _load(cls.root / "plan.json")
        cls.sequence = trials(cls.spec)
        tokenizer = _Characters.from_file("/local/qwen/tokenizer.json")
        tokenizer.no_padding()
        tokenizer.no_truncation()
        stack.enter_context(patch.object(g59_inputs, "_tokenizer", return_value=tokenizer))
        stack.enter_context(patch.object(g59_inputs, "score", return_value=True))
        for trial in cls.sequence:
            simulate(cls.root, cls.spec, trial)
            folder = trial_dir(cls.root, trial)
            if trial["prepare_only"]:
                _standby(folder, cls.spec, trial)
            if not trial["warmup"] and not trial["prefix_audit"]:
                _single_token_streams(folder)
        cls.report = g5_verify.verify(cls.root)

    def test_full_archive(self):
        r = self.report
        self.assertEqual(
            (r["status"], r["trials"], r["timing_trials"], r["groups_closed"]), ("G534_REVIEW", 185, 144, 1)
        )
        for block in r["by_background"].values():
            self.assertEqual(block["negative_control"]["n"], 6)
        for case in r["cases"]:
            for slot, arm in case["arms"].items():
                self.assertEqual("preparation" in arm, slot.startswith("warm"))
                if slot != "audit":
                    self.assertIn("peak", arm["windows"])
                if slot.startswith("warm"):
                    self.assertEqual(arm["width"], 1)
                    self.assertEqual(arm["preparation"]["hot_calls"], 0)
                    self.assertEqual(len(arm["preparation"]["standby_ms"]), 3)
                    self.assertEqual(
                        arm["timing"]["warm_plus_ttft_ms"],
                        arm["preparation"]["warm_ms"] + arm["timing"]["append_ttft_ms"],
                    )

    def test_corrupt_standby(self):
        t = next(t for t in self.sequence if t["prepare_only"] and not t["warmup"])
        folder = trial_dir(self.root, t)
        pool = topology(self.spec)
        route = pool.route(t["owner"], 4096)
        helper = f"helper-{route.order[1]}"
        for name, change in (
            ("worker", dict(warm_calls=9)),
            (helper, dict(calls=1)),
            (helper, dict(retained_layers=27)),
            (helper, dict(entry_seen_ns=0)),
            (helper, dict(prepare_only=False)),
            (helper, dict(prime_request="bad")),
        ):
            path = folder / "prepare" / f"{name}.json"
            original = _load(path)
            with self.subTest(change=change):
                save(path, dict(original, **change))
                try:
                    task = g59_inputs.for_run(self.spec, t["seed"], t["suffix"])
                    with self.assertRaises(ValueError):
                        g534_verify._observe(self.root, self.spec, pool, t, {}, {route.members: 1}, task)
                finally:
                    save(path, original)

    def test_missing_peak_is_not_an_invented_window(self):
        timing = dict(bg_pre16_ms=1, bg_event16_ms=2, bg_peak_contribution_ms=None)
        self.assertIn("excluded", g534_verify._windows({}, timing))
