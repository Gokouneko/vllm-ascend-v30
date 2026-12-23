# SPDX-License-Identifier: Apache-2.0
"""Check the G5.4 control matrix, per-rank padding receipts and layer-zero alignment on CPU."""

import json
import sys
import tempfile
import unittest
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import g53_numeric
import g54_verify
import launch_g5
from g1_verify import LAYERS, digest
from g5_plan import resolve, save, topology, trial_dir, trials
from test_g5_verify import _capture, _load, _write_rows
from test_g53_verify import _numeric
from test_launch_g1 import SHADOW

MASKS = {
    "native": [],
    "split": [],
    "qkv": ["qkv"],
    "qkv_zero": ["qkv"],
    "out": ["out"],
    "mlp": ["mlp"],
    "qkv_out": ["qkv", "out"],
    "qkv_mlp": ["qkv", "mlp"],
    "out_mlp": ["out", "mlp"],
    "padded": ["qkv", "out", "mlp"],
    "split_repeat": [],
    "native_repeat": [],
}


def _receipt(trial, route, rank):
    def hashes(kind, index):
        return {field: digest([kind, index, field]) for field in ("qkv_in", "qkv_out", "k", "v")}

    arm = trial["arm"]
    mask = MASKS[arm]
    # A native owner exposes the same logical 1024-row slices as all physical PCP ranks combined.
    indices = range(route.tokens // 1024) if route.width == 1 else [rank]
    probe = dict(
        rank=rank,
        width=route.width,
        shards=[hashes("append", i) for i in indices],
        decode=[] if rank else [hashes("decode", i) for i in range(8)],
    )
    return dict(
        arm=arm,
        projections=mask,
        offset=8 + rank * 1024 if rank and mask and arm != "qkv_zero" else 0,
        rows=8 + route.tokens if mask else route.shard + (0 if rank else 8),
        counts={name: LAYERS if name in mask else 0 for name in MASKS["padded"]},
        layer_zero=probe,
    )


def _archive(root):
    args = ["--g54", "--model", "/private/model", "--out", str(root), "--exp-dir", str(SHADOW), "--dry-run"]
    with patch.object(sys, "path", sys.path[:]):
        save(root / "plan.json", vars(launch_g5.parse(args)))
    spec = _load(root / "plan.json")
    folders = {}
    for t in trials(spec):
        rows = _capture(root, dict(spec, seed=t["seed"], pad_projections=t["pad_projections"]), t)
        folder = folders[t["source"], t["arm"]] = trial_dir(root, t)
        route = resolve(topology(spec), t, t["suffix"])
        state = dict(pid=50 + route.owner, group_id=200 + route.owner)
        save(folder / "warm.json", dict(_load(folder / "warm.json"), **state))
        worker = dict(_load(folder / "worker.json"), **state, g53_arm=t["arm"])
        owner_receipt = _receipt(t, route, 0)
        if t["source"] == 5:
            # Stream 0 occupies a different physical row in C but retains its logical inputs and outputs.
            bg = next(r for r in rows if r["turn"] == "bg" and r["index"] == 0)
            bg["output_ids"][32] = 24789
            bg["output_sha256"] = digest(bg["output_ids"])
            _write_rows(folder, rows)
            slot = 7 if t["mode"] == "C" else 0
            worker["top1"][slot] = 24789
            decode = owner_receipt["layer_zero"]["decode"]
            decode[slot], decode[0] = decode[0], decode[slot]
        save(folder / "entry.json", worker)
        worker["g53_mixed_logits"] = [digest(["mixed", token]) for token in worker["top1"]]
        save(folder / "worker.json", dict(worker, g54=owner_receipt))
        for rank, device in enumerate(route.order[1:], 1):
            path = folder / f"helper-{device}.json"
            save(path, dict(_load(path), g54=_receipt(t, route, rank)))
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


class TestG54Verify(unittest.TestCase):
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

    def preserve(self, path):
        self.restore.callback(path.write_bytes, path.read_bytes())
        return path

    def test_projection_plan_and_all_rank_alignment(self):
        spec = _load(self.root / "plan.json")
        self.assertEqual(spec["devices"], [4, 5, 6, 7])
        self.assertTrue(spec["g54"])
        self.assertFalse(spec["g53"])
        plan = trials(spec)
        self.assertEqual(len({t["port"] for t in plan}), 24)
        for group, owner, suffix in ((plan[:12], 7, 4096), (plan[12:], 5, 2048)):
            self.assertEqual([t["arm"] for t in group], list(MASKS))
            for trial in group:
                self.assertEqual((trial["owner"], trial["suffix"], trial["seed"]), (owner, suffix, 19886 + owner))
                self.assertEqual(trial["projections"], MASKS[trial["arm"]])
                self.assertEqual(trial["mode"], "B1" if trial["arm"].startswith("native") else "C")
        report = g54_verify.verify(self.root)
        self.assertEqual((report["status"], report["trials"], report["pcp_trials"]), ("G54_PASS", 24, 20))
        self.assertEqual({c["source"] for c in report["cases"]}, {7, 5})
        for case in report["cases"]:
            self.assertEqual(set(case["comparisons"]), set(MASKS) - {"native"})
            for arm, result in case["comparisons"].items():
                probe = result["layer_zero"]
                self.assertEqual((len(probe["shards"]), len(probe["decode"])), (case["suffix"] // 1024, 8))
                self.assertTrue(all(all(row.values()) for row in probe["shards"]))
                if case["source"] == 5:
                    self.assertTrue(all(result["focus_layer_zero"].values()))
                    self.assertEqual(probe["decode"][0]["qkv_in"], arm == "native_repeat")
        self.assertNotIn(digest(["append", 2, "qkv_in"]), json.dumps(report))

    def test_helper_difference_uses_logical_rank_and_does_not_leak_to_other_arms(self):
        # D7 owns the group, so D4 is the second logical shard even though it is physical rank zero.
        folder = self.folders[7, "qkv_zero"]
        path = self.preserve(folder / "helper-4.json")
        helper = _load(path)
        helper["g54"]["layer_zero"]["shards"][0]["qkv_out"] = digest(["different"])
        save(path, helper)
        log = self.preserve(folder / "requests.jsonl")
        rows = [json.loads(line) for line in log.read_text().splitlines()]
        reuse = next(r for r in rows if r["turn"] == "reuse")
        reuse["output_ids"][0] = 31888
        reuse["output_sha256"] = digest(reuse["output_ids"])
        _write_rows(folder, rows)
        report = g54_verify.verify(self.root)
        self.assertEqual(report["status"], "G54_REVIEW")
        arms = next(c for c in report["cases"] if c["source"] == 7)["comparisons"]
        shards = arms["qkv_zero"]["layer_zero"]["shards"]
        self.assertEqual([x["qkv_out"] for x in shards], [True, False, True, True])
        self.assertTrue(all(x["qkv_in"] for x in shards))
        self.assertTrue(all(x["qkv_out"] for x in arms["qkv"]["layer_zero"]["shards"]))
        self.assertEqual(arms["qkv_zero"]["targets"]["reuse"]["changed"], 1)
        self.assertEqual(arms["qkv"]["targets"]["reuse"]["changed"], 0)

    def test_bad_padding_receipts_are_rejected(self):
        for arm, name, field, value in (
            ("qkv", "helper-4", "offset", 0),
            ("qkv_zero", "helper-4", "offset", 1032),
            ("qkv", "worker", "rows", 1032),
            ("qkv", "worker", "projections", ["out"]),
            ("qkv", "helper-4", "counts", dict(qkv=27, out=0, mlp=0)),
            ("qkv", "helper-4", "rank", 0),
        ):
            with self.subTest(arm=arm, device=name, field=field):
                path = self.folders[7, arm] / f"{name}.json"
                original = path.read_bytes()
                try:
                    record = _load(path)
                    probe = record["g54"]
                    (probe["layer_zero"] if field == "rank" else probe)[field] = value
                    save(path, record)
                    with self.assertRaises(ValueError):
                        g54_verify.verify(self.root)
                finally:
                    path.write_bytes(original)
