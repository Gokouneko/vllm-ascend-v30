# SPDX-License-Identifier: Apache-2.0
"""Check the independent G4A projection and cache comparisons."""

from __future__ import annotations

import json
import unittest
from copy import deepcopy

from g1_verify import LAYERS
from g4a_compare import STAGES, check_probe, compare_probes
from g4r_append import KV


def _item():
    state = {field: ["a" * 64] * LAYERS for field in KV}
    state["last_hidden"] = "a" * 64
    return dict(
        turns=dict(append=dict(prompt_ids=[901234])),
        stages={side: dict.fromkeys(STAGES, "a" * 64) for side in ("D", "H")},
        trace=dict(append_state=state),
    )


class TestG4ACompare(unittest.TestCase):
    def test_helper_requires_all_padded_modules_and_its_own_stages(self):
        record = dict(
            side="H",
            arm="F",
            padded={name: [2056, 1032, 1024, LAYERS] for name in ("qkv", "o", "mlp")},
            stages={"H": _item()["stages"]["H"]},
        )
        check_probe(record, "H", "F", 8, 2048)
        for change in (
            dict(side="D"),
            dict(arm="Q"),
            dict(padded={"qkv": record["padded"]["qkv"]}),
            dict(stages=_item()["stages"]),
            dict(stages={"H": {"qkv_out": "b" * 64}}),
            dict(stages={"H": dict(record["stages"]["H"], qkv_out="x" * 64)}),
        ):
            with self.subTest(change=change), self.assertRaises(ValueError):
                check_probe({**record, **change}, "H", "F", 8, 2048)
        record["padded"]["o"][3] = float(LAYERS)
        with self.assertRaises(ValueError):
            check_probe(record, "H", "F", 8, 2048)

    def test_shards_separate_layer_zero_cache_from_live_projections(self):
        candidate = _item()
        candidate["stages"]["D"]["qkv_out"] = "b" * 64
        candidate["stages"]["H"]["o_in"] = "b" * 64
        state = candidate["trace"]["append_state"]
        state["d_v"][0] = state["h_k"][0] = state["h_v"][1] = state["last_hidden"] = "b" * 64
        result = compare_probes([(_item(), deepcopy(candidate)) for _ in range(3)])
        self.assertFalse(result["complete_match"])
        self.assertFalse(result["repeat_pairs_independent"])
        self.assertEqual(result["candidate_repeat"]["H"]["matched"], 3)
        self.assertEqual(result["native_repeat"]["D"]["matched"], 3)
        self.assertEqual(result["paired"]["last_hidden_matched"], 0)
        d, h = result["paired"]["D"], result["paired"]["H"]
        self.assertEqual(d["first_observed"], {"qkv_out": 3})
        self.assertEqual(h["first_observed"], {"kv0": 3})
        self.assertEqual(h["first_stage"], {"o_in": 3})
        self.assertEqual(h["first_kv_layer"], {"k": {"0": 3}, "v": {"1": 3}})
        self.assertEqual([h["stage_matches"][k] for k in ("qkv_out", "k0", "v0", "k1", "v1")], [3, 0, 3, 3, 0])
        for secret in ("901234", "a" * 64, "b" * 64):
            self.assertNotIn(secret, json.dumps(result))

    def test_exclusions_repeats_and_late_cache_mismatches(self):
        pairs = [(_item(), _item()) for _ in range(2)]
        self.assertTrue(compare_probes(pairs)["complete_match"])
        pairs[1][1]["trace"]["append_state"]["d_k"][27] = "b" * 64
        result = compare_probes(pairs)
        self.assertFalse(result["complete_match"])
        self.assertEqual(result["paired"]["D"]["first_observed"], {"deeper_kv": 1})
        self.assertEqual(result["candidate_repeat"]["D"]["first_kv_layer"]["k"], {"27": 1})
        pairs[1][1]["turns"]["append"]["prompt_ids"] = [99]
        result = compare_probes(pairs)
        self.assertFalse(result["complete_match"])
        self.assertEqual(result["paired"]["aligned"], 1)
        self.assertEqual(result["candidate_repeat"]["aligned"], 0)
        self.assertEqual(result["paired"]["D"]["first_kv_layer"]["k"], {})
