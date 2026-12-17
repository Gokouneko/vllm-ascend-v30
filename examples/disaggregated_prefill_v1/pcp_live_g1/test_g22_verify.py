# SPDX-License-Identifier: Apache-2.0
"""Full-size G2.2 evidence built from the client fixture without an accelerator."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from g1_verify import digest
from g2_verify import MIXED, WARM
from g22_plan import cache_salt, trial_dir, trials
from g22_verify import verify
from test_g2_verify import capture_arm, save


def read(path):
    return json.loads(path.read_text())


def make_trial(root, config, plan, trial, *, capture=capture_arm):
    index = trial["index"]
    folder = trial_dir(root, trial)
    turns = capture(folder, config)
    rows = [turns["prime"], *turns["bg"], turns["append"], turns["reuse"]]
    salt = cache_salt(plan["nonce"], index)
    (folder / "requests.jsonl").write_text("".join(json.dumps(dict(row, cache_salt=salt)) + "\n" for row in rows))
    warm = read(folder / "warm.json")
    if index == 0:
        record = read(folder / "warm_helper.json")
        half = trial.get("suffix", 4096) // 2
        save(root / "warm_helper.json", dict(**record, rehearsal_counts=[half] * 28, rehearsal_ms=1))
    else:
        warm.update(calls=0, exchange_ms=0, tx_bytes=0, rx_bytes=0)
    split = read(folder / "worker.json")["mode"] == "C"
    if split:
        # The per-trial H evidence references the one shared prefix receipt.
        (folder / "warm_helper.json").rename(folder / "fixture.json")
    warm.update(trial_index=index, source_request=read(root / "warm_helper.json")["request"])
    save(folder / "warm.json", warm)
    shadow = read(folder / "shadow.json")
    for row in shadow:
        row["step"] += 100 * index
    save(folder / "shadow.json", shadow)
    for key in ("worker", "helper") if split else ("worker",):
        path = folder / f"{key}.json"
        info = read(path)
        info.update(trial_index=index, prefix_sha256=warm["prefix_sha256"])
        if key == "worker":
            info.update(teardown_phase="resident", mixed_start_ns=turns["append"]["send_ns"], mixed_ms=0.000001)
            if "cell" in trial:
                info.update(cell=trial["cell"], suffix=trial["suffix"])
        if split:
            info["broadcasts"] = dict(wall_ms=[0.1] * 58, exchange_ms=[info["exchange_ms"] / 58] * 58)
        save(path, info)
    return turns


class TestG22Verify(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.out = Path(tmp.name)
        root = self.root = self.out / "C"
        root.mkdir()
        plan = dict(model="/m", pairs=2, port=29587, background=2, nonce="3" * 32)
        cfg = dict(
            seed=19884, background=2, bg_output=64, model="/m", d_device=9, helper_device=10, link_port=29587, pairs=2
        )
        save(self.out / "config.json", cfg)
        save(root / "g22.json", plan)
        for trial in trials(2):
            turns = make_trial(root, cfg, plan, trial)
        first, last = root / "00/C", root / "05/B1"
        reuse = read(last / "worker.json")["reuse_request"]
        request = read(first / "warm.json")["request"]
        save(root / "release.json", dict(request=request, reuse_request=reuse))
        start = turns["reuse"]["send_ns"]
        calls, tx, rx = (w + 3 * m for w, m in zip(WARM, MIXED))
        for key in ("worker", "helper"):
            who = read(first / f"{key}.json")
            info = {k: who[k] for k in ("pid", "group_id", "model", "visible", "prefix_sha256")}
            d = key == "worker"
            info.update(
                calls=calls,
                tx_bytes=tx if d else rx,
                rx_bytes=rx if d else tx,
                exchange_ms=4 if d else 7,
                request=request,
                release_request=reuse,
                teardown_ms=1e-6,
                teardown_start_ns=start,
                teardown_end_ns=start + 1,
            )
            save(root / f"{key}.json", info)

    def test_complete_and_partial(self):
        report = verify(self.out)
        self.assertEqual(report["status"], "G22_PASS", report["errors"])
        self.assertEqual(report["paired"]["pair_count"], 2)
        self.assertEqual(report["link"]["calls"], 203)
        self.assertNotIn("background", report["trials"][0]["metrics"])
        (self.root / "helper.json").rename(self.root / "finishing.json")
        self.assertEqual(verify(self.out, completed=6)["status"], "G22_PARTIAL")
        self.assertEqual(verify(self.out)["status"], "G22_FAIL")

    def test_reject_restarted_process_wrong_salt_or_early_teardown(self):
        for name, changes in (
            ("03/C/warm", dict(calls=29)),
            ("01/B1/worker", dict(pid=77)),
            ("04/C/helper", dict(trial_index=3)),
            ("g22", dict(nonce="a" * 32)),
            ("worker", dict(teardown_start_ns=1, teardown_end_ns=2)),
            ("helper", dict(calls=202)),
        ):
            with self.subTest(name=name):
                path = self.root / f"{name}.json"
                prior = read(path)
                save(path, {**prior, **changes})
                result = verify(self.out)
                self.assertEqual(result["status"], "G22_FAIL")
                self.assertIsNone(result["paired"])
                save(path, prior)

    def test_greedy_difference_preserves_raw_metrics_and_suppresses_pair_summary(self):
        path = self.root / "05/B1/requests.jsonl"
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        rows[-1]["output_ids"][-1] += 1
        rows[-1]["output_sha256"] = digest(rows[-1]["output_ids"])
        path.write_text("".join(json.dumps(row) + "\n" for row in rows))
        result = verify(self.out)
        self.assertEqual(result["status"], "G22_REVIEW", result["errors"])
        self.assertEqual(result["mismatches"][0]["turn"], "reuse")
        self.assertIsNone(result["paired"])
