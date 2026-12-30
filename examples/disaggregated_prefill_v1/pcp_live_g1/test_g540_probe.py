# SPDX-License-Identifier: Apache-2.0
"""CPU checks for real concurrent helper decodes and worker handoff receipts."""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch

from g1_verify import digest
from g540_client import helper_prompt
from g540_probe import HelperProbe, verify_probe


def prefill(req):
    return req.prompt


def batch(*cached, new=()):
    return NS(
        scheduled_new_reqs=new,
        num_scheduled_tokens={r: 1 for r in cached},
        scheduled_cached_reqs=NS(req_ids=list(cached)),
    )


class TestHelperProbe(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.trial = dict(index=7, seed=39987, mode="C", helper_load=4)
        self.device = 6
        self.set_load(4)

    def set_load(self, count):
        self.trial["helper_load"] = count
        self.requests = [NS(req_id=f"engine-{i}", prompt=helper_prompt(39987, 6, i)) for i in range(count)]
        self.streams = [
            dict(
                device=6,
                index=i,
                prompt_sha256=digest(req.prompt),
                first_ns=7,
                last_ns=400,
                request_id=req.req_id,
                response_id=f"resp-{i}",
            )
            for i, req in enumerate(self.requests)
        ]
        self.probe = HelperProbe(self.root, self.trial, self.device)
        self.ids = [r.req_id for r in self.requests]

    def run_probe(self):
        probe = HelperProbe(self.root, self.trial, 6)
        wake = NS(req_id="wake", prompt=[121] * 256)
        self.assertFalse(probe.observe(batch(new=[wake]), prefill))
        self.assertFalse(probe.observe(batch("wake"), prefill))
        load = self.trial["helper_load"]
        ids = self.ids[:load]
        for req in self.requests[:load][::-1]:
            self.assertFalse(probe.observe(batch(new=[req]), prefill))
        self.assertFalse(probe.observe(batch(*ids), prefill))
        (self.root / "armed.json").touch()

        wrong_size = batch(*ids)
        wrong_size.num_scheduled_tokens[ids[0]] = 2
        wrong_cache = batch(*ids)
        wrong_cache.scheduled_cached_reqs.req_ids[0] = "other"
        for invalid in (wrong_size, wrong_cache, batch(*ids, "foreign"), batch(*ids, new=[wake])):
            self.assertFalse(probe.observe(invalid, prefill))
        with patch("g540_probe.time.monotonic_ns", side_effect=[100, 200]):
            self.assertTrue(probe.observe(batch(*reversed(ids)), prefill))
            probe.finish()
        self.assertFalse(probe.observe(batch(*ids), prefill))
        with self.assertRaisesRegex(ValueError, "repeated"):
            probe.finish()
        receipt = verify_probe(self.root, self.trial, 6, self.streams[:load][::-1])
        self.assertEqual(receipt["decode_steps_before"], 1)
        self.assertEqual(receipt["pause_ms"], 0.0001)

    def test_split(self):
        self.run_probe()

    def test_at_helper_capacity(self):
        self.set_load(24)
        self.run_probe()

    def test_local(self):
        self.trial.update(mode="B1", helper_load=1)
        self.run_probe()

    def test_duplicate_admission_and_early_drain(self):
        new = batch(new=self.requests)
        self.probe.observe(new, prefill)
        with self.assertRaisesRegex(ValueError, "Ambiguous"):
            self.probe.observe(new, prefill)
        step = batch(*self.ids)
        step.finished_req_ids = {self.ids[2]}
        with self.assertRaisesRegex(ValueError, "drained"):
            self.probe.observe(step, prefill)

    def test_early_arm(self):
        self.probe.observe(batch(new=self.requests), prefill)
        (self.root / "armed.json").touch()
        with self.assertRaisesRegex(ValueError, "prior complete"):
            self.probe.observe(batch(*self.ids), prefill)
        with self.assertRaisesRegex(ValueError, "Missing"):
            self.probe.finish()

    def test_tampered_receipt(self):
        self.run_probe()
        path = self.root / "g540-6.json"
        row = json.loads(path.read_text())
        for bad in (
            dict(index=8),
            dict(mode="B1"),
            dict(decode_steps_before=0),
            dict(start_ns=6),
            dict(resume_ns=401),
            dict(cached_ids=self.ids[:-1] + ["wake"]),
            dict(scheduled={r: 2 for r in self.ids}),
            dict(requests=row["requests"][::-1]),
        ):
            with self.subTest(bad=bad):
                path.write_text(json.dumps(dict(row, **bad)))
                with self.assertRaises(ValueError):
                    verify_probe(self.root, self.trial, 6, self.streams)
