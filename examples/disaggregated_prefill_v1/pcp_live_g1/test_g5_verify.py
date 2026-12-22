# SPDX-License-Identifier: Apache-2.0
"""Run the G5 audit on CPU with real G2 client streams and simulated worker receipts."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from g1_verify import digest
from g5_plan import WAKE_MATCH, details, resolve, topology, trial_dir, trials, wake_id, wake_prompt
from g5_verify import verify, verify_trial
from g22_plan import cache_salt
from test_g2_verify import save
from test_g3_sizes import KV_MIB, capture_arm


def _load(path):
    return json.loads(path.read_text())


def _write_rows(folder, rows):
    (folder / "requests.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))


def _capture(root, spec, trial):
    suffix, owner = trial["suffix"], trial["owner"]
    route = resolve(topology(spec), trial, suffix)
    src = root / "client" / str(trial["index"]) / trial["mode"]
    turns = capture_arm(src, dict(spec, d_device=owner, helper_device=0), suffix)
    folder = trial_dir(root, trial)
    folder.mkdir()
    rows = [turns["prime"], turns["append"], turns["reuse"], *turns["bg"]]
    for row in rows:
        row["cache_salt"] = cache_salt(spec["nonce"], trial["index"])
    _write_rows(folder, rows)
    save(folder / "armed.json", dict(_load(src / "armed.json"), port=trial["port"]))
    save(folder / "shadow.json", _load(src / "shadow.json"))
    warm = _load(src / "warm.json")
    save(folder / "warm.json", warm)
    worker = _load(src / "worker.json")
    ids = turns["append"]["prompt_ids"][8192:]
    width, shard = route.width, route.shard
    hashes = [digest(ids[i : i + shard]) for i in range(0, suffix, shard)]
    worker.update(
        route=details(route),
        width=width,
        shard=shard,
        shard_hashes=hashes,
        counts=[shard + spec["background"]] * 28,
        pad_projections=width > 1 and spec["pad_projections"],
    )
    if width > 1:
        kv = KV_MIB[suffix] * 2**21 // width
        worker.update(calls=28 * width + 2, tx_bytes=kv + 8 * suffix, rx_bytes=(width - 1) * kv + 4096)
        save(folder / "open.json", dict(request=warm["request"], route=details(route)))
        for rank, device in enumerate(route.order[1:], 1):
            wake = wake_id(spec, trial, device)
            response = f"cmpl-uuid-{device}"
            receipt = dict(request_id=wake, response_id=response, n_tokens=8, final_route="pd")
            state = dict(
                model=spec["model"], pid=50 + device, group_id=200 + device, visible=str(device), route=details(route)
            )
            join = dict(**state, local_request=response + "-0")
            if "wake_match" in spec:
                join["wake_prompt_sha256"] = receipt["prompt_sha256"] = digest(wake_prompt(wake))
            save(folder / f"wake-{device}.json", receipt)
            save(folder / f"join-{device}.json", join)
            save(folder / f"warm-{device}.json", dict(request=warm["request"], prefix_sha256=warm["prefix_sha256"]))
            save(
                folder / f"helper-{device}.json",
                dict(
                    **state,
                    rank=rank,
                    request=worker["request"],
                    shard_sha256=hashes[rank],
                    prefix_sha256=warm["prefix_sha256"],
                    counts=[shard] * 28,
                    calls=worker["calls"],
                    exchange_ms=2,
                    tx_bytes=kv + (4096 if rank == width - 1 else 0),
                    rx_bytes=(width - 1) * kv + 8 * suffix + (4096 if rank != width - 1 else 0),
                ),
            )
    save(folder / "entry.json", worker)
    save(folder / "worker.json", worker)
    return rows


class TestG5Verify(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.spec = dict(
            experiment="G5",
            wake_match=WAKE_MATCH,
            seed=19884,
            background=2,
            bg_output=64,
            model="/m",
            nonce="test",
            p_device=8,
            devices=list(range(8)),
            owners=[6],
            lengths=[4096],
            rules="2048:2,4096:4",
            link_port=29587,
            pad_projections=True,
        )

    def capture(self):
        save(self.root / "plan.json", self.spec)
        for trial in trials(self.spec):
            self.rows = _capture(self.root, self.spec, trial)
            self.trial = trial
            self.folder = trial_dir(self.root, trial)

    def test_rotating_owner_and_unmatched_native(self):
        self.spec["lengths"] = [1024, 2048, 4096]
        self.capture()
        summary = verify(self.root)
        self.assertEqual(summary["status"], "G5_PASS")
        self.assertEqual(summary["wake_match"], WAKE_MATCH)
        self.assertEqual(summary["pcp_trials"], 2)
        self.assertEqual([r["width"] for r in summary["trials"]], [1, 1, 2, 1, 4])
        last = summary["trials"][-1]
        self.assertEqual(last["order"], [6, 7, 4, 5])
        self.assertEqual((last["owner_rows"], last["helper_rows"]), (1026, [1024] * 3))
        self.assertNotIn("/m", json.dumps(summary))
        record, _ = verify_trial(self.root, dict(self.spec, model=Path("/m")), self.trial)
        self.assertEqual(record, last)

    def test_old_wake_receipts_remain_verifiable(self):
        del self.spec["wake_match"]
        self.capture()
        summary = verify(self.root)
        self.assertEqual(summary["status"], "G5_PASS")
        self.assertNotIn("wake_match", summary)

    def test_reject_partial_or_forged_wake_proof(self):
        self.capture()
        legacy = {k: v for k, v in self.spec.items() if k != "wake_match"}
        with self.assertRaisesRegex(ValueError, "Missing G5 wake protocol"):
            verify_trial(self.root, legacy, self.trial)
        for name, key in (("wake-4", "prompt_sha256"), ("join-4", "wake_prompt_sha256")):
            path = self.folder / f"{name}.json"
            save(path, dict(_load(path), **{key: "0" * 64}))
            with self.assertRaisesRegex(ValueError, "wake prompt mismatch"):
                verify_trial(self.root, self.spec, self.trial)

    def test_unmatched_odd_block_count_uses_scheduler_rounding(self):
        self.spec["lengths"] = [2176]
        with patch.dict(KV_MIB, {2176: 119}):
            self.capture()
        path = self.folder / "shadow.json"
        shadow = _load(path)
        shadow[0].update(would_owner=1024, would_helper=1152)
        save(path, shadow)
        summary = verify(self.root)
        self.assertEqual(summary["pcp_trials"], 0)
        self.assertEqual(summary["trials"][0]["owner_rows"], 2178)

    def test_block_invalid_receipts(self):
        self.capture()
        for name, change in (
            ("worker", dict(top1=[32, 32, 9])),
            ("worker", dict(reuse_hit=8192)),
            ("worker", dict(kv_checked=False)),
            ("worker", dict(pad_projections=False)),
            ("helper-5", dict(tx_bytes=112 * 2**20)),
            ("helper-7", dict(shard_sha256="x" * 64)),
            ("helper-4", dict(rank=1)),
            ("helper-4", dict(counts=[2048] * 28)),
            ("join-4", dict(local_request="wrong")),
            ("join-4", dict(wake_prompt_sha256=None)),
            ("wake-4", dict(prompt_sha256=None)),
            ("wake-7", dict(n_tokens=0)),
            ("warm-5", dict(prefix_sha256="b" * 64)),
            ("entry", dict(route={})),
        ):
            path = self.folder / f"{name}.json"
            original = _load(path)
            save(path, dict(original, **change))
            with self.subTest(name=name, change=change), self.assertRaises(ValueError):
                verify_trial(self.root, self.spec, self.trial)
            save(path, original)
        save(self.folder / "helper-1.json", {})
        with self.assertRaisesRegex(ValueError, "participant"):
            verify_trial(self.root, self.spec, self.trial)

    def test_review_drift_without_token_values(self):
        self.capture()
        row = self.rows[2]
        row["output_ids"][3] = 11123
        row["output_sha256"] = digest(row["output_ids"])
        _write_rows(self.folder, self.rows)
        summary = verify(self.root)
        self.assertEqual(summary["status"], "G5_REVIEW")
        self.assertEqual(
            summary["pairs"][0]["mismatches"], [dict(turn="reuse", field="output_ids", index=0, position=3)]
        )
        self.rows[0]["cache_salt"] = "wrong"
        _write_rows(self.folder, self.rows)
        with self.assertRaisesRegex(ValueError, "salt"):
            verify(self.root)
