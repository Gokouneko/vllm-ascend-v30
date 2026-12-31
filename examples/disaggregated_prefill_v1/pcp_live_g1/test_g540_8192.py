# SPDX-License-Identifier: Apache-2.0
"""Offline checks of the common helper load across separate G5.40 long-append runs."""

import unittest
from unittest.mock import patch

import g540_stats as stats
from g513_plan import ABBA, BAAB
from review_g540_8192 import compare
from test_g540_stats import _cases540


def _report(owner):
    loads = [1, 2] if owner == 4 else [2, 3, 4]
    cases = []
    for c in _cases540(lengths=[8192], helpers=loads):
        if c["background"] != 4:
            continue
        c["background"] = owner
        if owner == 8:
            c["history_and_first4_background_sha256"] = c["history_and_background_sha256"]
            c["history_and_background_sha256"] += "-four-more"
        order = ABBA if c["iteration"] % 2 else BAAB
        c["order"] = "ABBA" if order == ABBA else "BAAB"
        for index, slot in enumerate((*order, "audit")):
            c["arms"][slot].update(
                index=5 * len(cases) + index,
                reuse_prompt_sha256="f" * 64,
                answer_reuse=True,
                append_emitted_reuse_answer=False,
                readback=dict(reuse_hit=16384),
            )
        cases.append(c)
    args = dict(owner_loads=[owner], helper_loads=loads, lengths=[8192], answer_reuse=True)
    report = stats.summarize(cases, **args)
    report.update(
        smoke=False,
        devices=[1, 2, 3, 7],
        checkpoint={"name": "Qwen3-30B-A3B"},
        budget=8320,
        max_model_len=16640,
        gpu_memory_utilization=0.975,
        memory=dict(
            owner_blocks=136 + 3 * owner, helper_blocks=132, block_bytes=12582912, hccl_mb=80, audit_reference="cpu"
        ),
        execution=[],
        warmup=[],
        drain=[],
        **args,
    )
    return report


class TestLongAppend(unittest.TestCase):
    def setUp(self):
        # Exercise the actual aggregate review on synthetic cases without NPU execution receipts.
        checks = patch("g540_stats._receipts")
        self.reviewed = checks.start()
        self.addCleanup(checks.stop)
        self.four, self.eight = _report(4), _report(8)

    def test_separate_weighted_baselines_and_seed_counts(self):
        lines = compare(self.four, self.eight).splitlines()
        self.assertEqual(self.reviewed.call_count, 2)
        self.assertEqual(
            lines[-2].split(), ["4", "2", "30.000/27.000", "20.000/22.000", "24.000/24.000", "+0.000%", "+0.000", "0/6"]
        )
        self.assertEqual(
            lines[-1].split(),
            ["8", "2", "30.000/27.000", "20.000/22.000", "25.714/24.857", "+3.333%", "+12.000", "6/6"],
        )

    def test_reject_mismatched_inputs_and_order(self):
        case = self.eight["cases"][0]
        with (
            patch.dict(case, history_and_first4_background_sha256="wrong"),
            self.assertRaisesRegex(ValueError, "History"),
        ):
            compare(self.four, self.eight)
        with patch.dict(case, order="BAAB"), self.assertRaises(ValueError):
            compare(self.four, self.eight)
        with patch.dict(case["arms"]["native2"], reuse_prompt_sha256="b" * 64), self.assertRaises(ValueError):
            compare(self.four, self.eight)
        for c in self.eight["cases"]:
            if c["iteration"] == 1:
                for arm in c["arms"].values():
                    arm["helper_streams"][0]["prompt_sha256"] = "different"
        with self.assertRaisesRegex(ValueError, "helper inputs"):
            compare(self.four, self.eight)

    def test_reject_wrong_deployment_or_missing_case(self):
        with patch.dict(self.eight, devices=[2, 1, 3, 7]), self.assertRaisesRegex(ValueError, "devices"):
            compare(self.four, self.eight)
        with patch.dict(self.eight["memory"], helper_blocks=130), self.assertRaisesRegex(ValueError, "helper_blocks"):
            compare(self.four, self.eight)
        self.eight["cases"].pop(0)
        with self.assertRaises(ValueError):
            compare(self.four, self.eight)


if __name__ == "__main__":
    unittest.main()
