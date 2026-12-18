# SPDX-License-Identifier: Apache-2.0
"""Exercise G4B transfer summaries on in-memory controls and saved results."""

from __future__ import annotations

import json
import unittest
from collections import Counter
from copy import deepcopy

from g4b_summary import compact


def _comparison():
    controls = ("paired", "native_repeat", "candidate_repeat")
    diagnosis = {name: dict(comparisons=16, aligned=16, changed=0) for name in controls}
    diagnosis["native_repeat"].update(aligned=0, excluded=Counter(different_kv=16))
    diagnosis.update(aligned_by_stream=[1] * 16, changed_by_stream=[0] * 16, replay={"oversized": "x" * 20000})
    trace = dict(
        aligned=16,
        same_output_hidden_kv=16,
        diagnosis=diagnosis,
        focus=[dict(pair=1, excluded=None, first_output=None, first_later_hidden=None)],
        position_review=dict(
            details=[
                dict(
                    pair=1,
                    background=[],
                    focus=dict(common_tail=dict(status="compared", compared=94, first_hidden=None)),
                )
            ]
        ),
    )
    append = {name: dict(comparisons=1, aligned=1, matched=1, differences=[]) for name in controls}
    shard = dict(matched=1, first_observed=Counter(), first_stage=Counter(), stage_matches={"qkv_out": 1})
    projections = {name: dict(D=deepcopy(shard), H=deepcopy(shard)) for name in controls}
    return dict(
        status="REVIEW", review_reasons=["repeat_coverage"], trace=trace, append=append, projections=projections
    )


def _report():
    cell = dict(
        status="REVIEW",
        selection={"D": {"qkv": [2064, 0]}, "H": {"mlp": [4112, 2064]}},
        comparisons={"F": _comparison(), "L": _comparison()},
    )
    return dict(status="G4B_REVIEW", by_arm={"L": dict(shapes=1)}, cells=[cell])


class TestSummary(unittest.TestCase):
    def test_in_memory_and_saved_results_agree_without_losing_repeat_differences(self):
        r = _report()
        control = r["cells"][0]["comparisons"]["L"]
        control["append"]["candidate_repeat"].update(
            matched=0,
            differences=[
                dict(
                    pairs=[1, 2],
                    first_output=0,
                    first_reuse_output="different_input",
                    first_kv_layer=dict(d_k=None, h_v=0),
                    last_hidden_changed=True,
                )
            ],
        )
        control["projections"]["candidate_repeat"]["H"].update(
            matched=0, first_observed=Counter(kv0=1), first_stage=Counter(o_out=1)
        )
        original = deepcopy(r)
        result = compact(r)
        self.assertEqual(original, r)
        self.assertEqual(result, compact(json.loads(json.dumps(r))))
        self.assertEqual(result["by_arm"], r["by_arm"])
        self.assertEqual(result["cells"][0]["selection"], r["cells"][0]["selection"])
        row = result["cells"][0]["comparisons"]["L"]
        self.assertEqual(row["decode"]["native_repeat"]["excluded"], {"different_kv": 16})
        self.assertEqual(row["focus"][0]["tail"]["compared"], 94)
        summary = row["append"]["candidate_repeat"]
        self.assertEqual((summary["output_matched"], summary["reuse_matched"], summary["reuse_excluded"]), (0, 0, 1))
        self.assertEqual(summary["differences"][0]["first_kv_layer"], dict(h_v=0))
        self.assertEqual(row["projections"]["candidate_repeat"]["H"]["first_observed"], {"kv0": 1})
        self.assertNotIn("oversized", json.dumps(result))

    def test_before_send_is_independent_of_mixed_step_and_missing_is_not_a_pass(self):
        r = _report()
        left, right = r["cells"][0]["comparisons"].values()
        left["trace"]["diagnosis"]["paired"].update(aligned=0, excluded={"different_position": 16})
        trace = right["trace"]
        trace["diagnosis"]["paired"].update(changed=1, state_changed=1)
        trace["position_review"]["details"][0]["background"] = [
            dict(
                stream=2,
                first_output=0,
                received_before_send=[True, True],
                vs_mixed=["before", "before"],
                trace_exclusion="different_position",
            ),
            dict(
                stream=4,
                first_output=33,
                received_before_send=[False, False],
                vs_mixed=["at", "before"],
                trace_exclusion=None,
            ),
        ]
        full, local = compact(r)["cells"][0]["comparisons"].values()
        self.assertIsNone(full["decode"]["aligned_change"])
        self.assertTrue(local["decode"]["aligned_change"])
        self.assertEqual(local["branches"]["received_before_send"], {"both": 1, "neither": 1})
        self.assertEqual(local["branches"]["vs_mixed"], {"before/before": 1, "at/before": 1})
        self.assertEqual(local["branches"]["examples"][0]["first_output"], 33)

    def test_empty_partial_and_failure(self):
        for report in (
            {},
            dict(status="G4B_PARTIAL", cells=[]),
            dict(status="G4B_FAIL", stage="verify", errors={"trial-1": "bad"}, diagnostics={"current": {"index": 1}}),
        ):
            with self.subTest(report=report):
                self.assertEqual(compact(report), report)
