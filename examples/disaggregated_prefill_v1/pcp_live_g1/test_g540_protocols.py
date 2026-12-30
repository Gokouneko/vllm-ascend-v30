# SPDX-License-Identifier: Apache-2.0
"""Protocol diagnostics on compact paired G5.40 summaries."""

import json
import unittest

from g540_protocols import compare


def _report(fixed):
    cases = []
    for seed in range(39987, 39993):
        arms = {"audit": {}}
        for slot in ("native1", "native2", "pcp1", "pcp2"):
            arms[slot] = dict(
                append_prompt_sha256=f"prompt-{seed}",
                readback=dict(reuse_hit=12288),
                reuse_leaked=False,
                correct=dict(reuse=not fixed),
            )
        cases.append(dict(seed=seed, arms=arms))
    n = 12 if fixed else 0
    score = dict(n=n, excluded=12 - n, both_correct=0, both_wrong=n, lost=0, gained=0)
    cell = dict(paired_scores=dict(reuse=score))
    return dict(
        status="G540_REVIEW",
        trials=34,
        owner_loads=[24],
        helper_loads=[4],
        lengths=[4096],
        devices=[6, 7, 10, 11],
        checkpoint={"name": "qwen"},
        fixed_reuse=fixed,
        cases=cases,
        by_background={"24": dict(by_helper_load={"4": dict(by_length={"4096": cell})})},
    )


class TestProtocols(unittest.TestCase):
    def test_matched_directions_and_distinct_denominators(self):
        fixed, actual = _report(True), _report(False)
        fixed["cases"][0]["arms"]["native1"]["append_emitted_reuse_answer"] = True
        actual["cases"][0]["arms"]["native1"]["reuse_leaked"] = True
        actual["cases"][0]["arms"]["native2"]["correct"]["reuse"] = False
        actual["cases"].reverse()
        result = compare(fixed, actual)
        self.assertNotIn("prompt-", json.dumps(result))
        b1 = result["by_mode"]["B1"]
        self.assertEqual(b1["fixed"], dict(n=12, correct=0, leaked=0))
        self.assertEqual(b1["conversation"], dict(n=11, correct=10, leaked=1))
        self.assertEqual(
            b1["intersection"],
            dict(n=11, both_correct=0, both_wrong=1, fixed_only_correct=0, conversation_only_correct=10),
        )
        self.assertEqual(result["by_mode"]["PCP4"]["intersection"]["conversation_only_correct"], 12)
        self.assertEqual(result["strict_pairs"]["conversation"]["excluded"], 12)
        self.assertEqual(result["strict_pairs"]["fixed"]["both_wrong"], 12)

    def test_reject_unmatched_runs(self):
        fixed, actual = _report(True), _report(False)
        with self.assertRaises(ValueError):
            compare(actual, fixed)
        arm = actual["cases"][2]["arms"]["pcp2"]
        arm["readback"]["reuse_hit"] = 8192
        with self.assertRaisesRegex(ValueError, "reuse hit"):
            compare(fixed, actual)
        arm["readback"]["reuse_hit"] = 12288
        arm["append_prompt_sha256"] = "mismatch"
        with self.assertRaisesRegex(ValueError, "Append input"):
            compare(fixed, actual)
        actual["cases"][2]["seed"] = 39987
        with self.assertRaisesRegex(ValueError, "six G5.40 seeds"):
            compare(fixed, actual)


if __name__ == "__main__":
    unittest.main()
