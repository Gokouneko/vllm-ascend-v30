# SPDX-License-Identifier: Apache-2.0
"""Verify G5.5 candidate equivalence against both native baselines and the second split."""

import json
import sys
import tempfile
import unittest
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import g53_numeric
import g55_verify
import launch_g5
from g1_verify import LAYERS, digest
from g5_plan import resolve, save, topology, trial_dir, trials
from test_g5_verify import _capture, _load, _write_rows
from test_g53_verify import _numeric
from test_g54_verify import _receipt
from test_launch_g1 import SHADOW

ALL = ["qkv", "out", "gate", "down"]
OPERATORS = {
    "native": [],
    "split": [],
    "padded": [],
    "qkv": ["qkv"],
    "out_mlp": ["out", "gate", "down"],
    "qkv_out_gate": ["qkv", "out", "gate"],
    "native_candidate": ALL,
    "candidate": ALL,
    "candidate_repeat": ALL,
    "native_repeat": [],
}


def _plan(root, *options):
    args = ["--g55", "--model", "/private/model", "--out", str(root), "--exp-dir", str(SHADOW), "--dry-run"]
    with patch.object(sys, "path", sys.path[:]):
        return vars(launch_g5.parse([*args, *options]))


def _archive(root):
    save(root / "plan.json", _plan(root))
    spec = _load(root / "plan.json")
    folders = {}
    for t in trials(spec):
        arm, source = t["arm"], t["source"]
        rows = _capture(root, dict(spec, seed=t["seed"], pad_projections=arm == "padded"), t)
        folder = folders[source, arm] = trial_dir(root, t)
        route = resolve(topology(spec), t, t["suffix"])
        state = dict(pid=50 + route.owner, group_id=200 + route.owner)
        save(folder / "warm.json", dict(_load(folder / "warm.json"), **state))
        worker = dict(_load(folder / "worker.json"), **state, g53_arm=arm)
        # The same logical stream can occupy different rows in the two native and the PCP paths.
        slot = 0 if t["mode"] == "B1" else 7
        if source == 5:
            bg = next(r for r in rows if r["turn"] == "bg" and r["index"] == 0)
            bg["output_ids"][32] = worker["top1"][slot] = 24789
            bg["output_sha256"] = digest(bg["output_ids"])
            _write_rows(folder, rows)
        save(folder / "entry.json", worker)
        worker["g53_mixed_logits"] = [digest(["mixed", token]) for token in worker["top1"]]
        for rank, device in enumerate(route.order):
            path = folder / (f"helper-{device}.json" if rank else "worker.json")
            # Reuse the G5.4 full-padding and effective-row probe layouts independently of the new plan.
            control = "padded" if arm == "padded" else "split"
            probe = dict(_receipt(dict(arm=control), route, rank), arm=arm)
            if not rank and source == 5:
                decode = probe["layer_zero"]["decode"]
                decode[slot], decode[0] = decode[0], decode[slot]
            receipt = dict(
                backend="triton",
                operators=OPERATORS[arm],
                rows=route.shard + (0 if rank else 8),
                counts={name: LAYERS if name in OPERATORS[arm] else 0 for name in ALL},
            )
            save(path, dict(_load(path) if rank else worker, g54=probe, g55=receipt))
        save(
            folder / "g53-reuse.json",
            dict(
                request=worker["reuse_request"],
                append_request=worker["request"],
                pages_match=True,
                k=[digest(["k", i]) for i in range(LAYERS)],
                v=[digest(["v", i]) for i in range(LAYERS)],
                logits=digest(["reuse", 0]),
            ),
        )
    return folders


class TestG55Verify(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.root = Path(tmp.name)
        cls.folders = _archive(cls.root)

    def setUp(self):
        self.restore = ExitStack()
        self.addCleanup(self.restore.close)
        self.restore.enter_context(patch.object(g53_numeric, "compare", side_effect=_numeric))
        self.restore.enter_context(patch.object(g53_numeric, "logits_pair", return_value=dict(output_match=True)))

    def preserve(self, source, arm, filename):
        path = self.folders[source, arm] / filename
        self.restore.callback(path.write_bytes, path.read_bytes())
        return path

    def test_two_native_baselines_and_unpadded_candidates(self):
        spec = _load(self.root / "plan.json")
        self.assertEqual(spec["linear_backend"], "triton")
        self.assertEqual(_plan(self.root, "--linear-backend", "ascendc")["linear_backend"], "ascendc")
        plan = trials(spec)
        self.assertEqual([t["arm"] for t in plan], list(OPERATORS) * 2)
        for t in plan:
            arm = t["arm"]
            self.assertEqual(t["operators"], OPERATORS[arm])
            self.assertEqual(t["mode"], "B1" if arm.startswith("native") else "C")
            self.assertEqual(t["pad_projections"], arm == "padded")
        # A change in the unmodified split is expected and must not disqualify the replacement.
        path = self.preserve(7, "split", "g53-reuse.json")
        capture = _load(path)
        capture["k"][2] = digest(["original split drift"])
        save(path, capture)
        report = g55_verify.verify(self.root)
        self.assertEqual((report["status"], report["trials"], report["pcp_trials"]), ("G55_PASS", 20, 14))
        self.assertEqual(report["linear_backend"], "triton")
        self.assertEqual([c["source"] for c in report["cases"]], [7, 5])
        for i, case in enumerate(report["cases"]):
            self.assertEqual(set(case["comparisons"]), set(OPERATORS) - {"native"})
            for arm, result in case["comparisons"].items():
                self.assertEqual(result["exact"], i != 0 or arm != "split")
            base = i * len(OPERATORS)
            self.assertEqual(case["candidate_vs_native_candidate"]["trials"], [base + 6, base + 7])
            self.assertEqual(case["candidate_vs_repeat"]["trials"], [base + 7, base + 8])
            self.assertTrue(case["candidate_vs_native_candidate"]["exact"])
            self.assertTrue(case["candidate_vs_repeat"]["exact"])
        self.assertNotIn(digest(["k", 0]), json.dumps(report))

    def test_candidate_matches_itself_but_not_original_native(self):
        # D4 is the second logical shard in the group led by D7.
        for arm in ("native_candidate", "candidate", "candidate_repeat"):
            native = arm == "native_candidate"
            path = self.preserve(7, arm, "worker.json" if native else "helper-4.json")
            record = _load(path)
            record["g54"]["layer_zero"]["shards"][1 if native else 0]["qkv_out"] = digest(["new kernel"])
            save(path, record)
            path = self.preserve(7, arm, "g53-reuse.json")
            capture = _load(path)
            capture["k"][0] = digest(["new K"])
            save(path, capture)
        report = g55_verify.verify(self.root)
        self.assertEqual(report["status"], "G55_CANDIDATE")
        first = report["cases"][0]
        old = first["comparisons"]["candidate"]
        self.assertTrue(old["same_outputs"])
        self.assertFalse(old["exact"])
        self.assertEqual(old["numeric"]["changed_kv_tensors"], 1)
        self.assertEqual([r["qkv_out"] for r in old["layer_zero"]["shards"]], [True, False, True, True])
        self.assertTrue(first["candidate_vs_native_candidate"]["exact"])
        self.assertTrue(first["candidate_vs_repeat"]["exact"])
        self.assertTrue(report["cases"][1]["comparisons"]["candidate"]["exact"])

    def test_repeat_must_cover_every_helper_shard(self):
        path = self.preserve(7, "candidate_repeat", "helper-6.json")
        record = _load(path)
        record["g54"]["layer_zero"]["shards"][0]["qkv_out"] = digest(["repeat drift"])
        save(path, record)
        report = g55_verify.verify(self.root)
        self.assertEqual(report["status"], "G55_REVIEW")
        first = report["cases"][0]
        self.assertTrue(first["candidate_vs_native_candidate"]["exact"])
        self.assertFalse(first["candidate_vs_repeat"]["exact"])
        changed = first["candidate_vs_repeat"]["layer_zero"]["shards"]
        self.assertEqual([r["qkv_out"] for r in changed], [True, True, True, False])

    def test_new_native_focus_drift_requires_review_even_with_matching_tokens(self):
        path = self.preserve(5, "native_candidate", "worker.json")
        record = _load(path)
        record["g53_mixed_logits"][0] = digest(["drift"])
        save(path, record)
        report = g55_verify.verify(self.root)
        self.assertEqual(report["status"], "G55_REVIEW")
        result = report["cases"][1]["candidate_vs_native_candidate"]
        self.assertTrue(result["same_outputs"])
        self.assertTrue(result["target_tensors_equal"])
        self.assertFalse(result["focus_layer_zero"]["logits_equal"])
        self.assertFalse(result["exact"])

    def test_stable_native_controls_required(self):
        path = self.preserve(7, "padded", "g53-reuse.json")
        capture = _load(path)
        capture["v"][4] = digest(["padded V drift"])
        save(path, capture)
        report = g55_verify.verify(self.root)
        self.assertEqual(report["status"], "G55_REVIEW")
        self.assertFalse(report["cases"][0]["comparisons"]["padded"]["exact"])

    def test_reject_incorrect_backend_shape_operator_or_call_count(self):
        for arm, name, key, changes in (
            ("native", "worker", "g55", dict(operators=ALL)),
            ("padded", "helper-4", "g54", dict(offset=0)),
            ("qkv", "worker", "g55", dict(backend="ascendc")),
            ("qkv", "helper-4", "g55", dict(counts=dict(qkv=27, out=0, gate=0, down=0))),
            ("candidate", "worker", "g55", dict(rows=4104)),
            ("candidate", "helper-6", "g55", dict(rows=1032)),
        ):
            with self.subTest(arm=arm, rank=name, change=changes):
                path = self.folders[7, arm] / f"{name}.json"
                original = path.read_bytes()
                try:
                    record = _load(path)
                    record[key].update(changes)
                    save(path, record)
                    with self.assertRaises(ValueError):
                        g55_verify.verify(self.root)
                finally:
                    path.write_bytes(original)
