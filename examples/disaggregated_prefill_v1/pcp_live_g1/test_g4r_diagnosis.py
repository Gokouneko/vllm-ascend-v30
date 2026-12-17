# SPDX-License-Identifier: Apache-2.0
"""Small verified-row fixtures for the offline G4R decode contrasts."""

from __future__ import annotations

import json
import unittest

from g4_plan import R_STAGES, REPLAYS
from g4r_diagnosis import diagnose
from g32_plan import FOCUS


def _pair(k, n, label="S"):
    def record(candidate):
        # Deliberately assign different physical slots across arms and repetitions.
        slots = [(s + k + candidate) % n for s in range(n)]
        hashes = [f"{slots.index(i):064x}" for i in range(n)]
        layers = [{f: hashes.copy() for f in (*R_STAGES, "history", "written")} for _ in range(2)]
        data = dict(layers=layers, hidden=hashes.copy())
        if not candidate:
            data["replay"] = {name: [hashes.copy() for _ in layers] for name in REPLAYS}
        if n > FOCUS:
            data["tail"] = dict(widths=[n] * 3, rows=[n] * 3, slots=[slots[FOCUS]] * 3, hidden=["ok"] * 3)
        return dict(
            summary=dict(g4_candidate=label),
            info=dict(trial=2 * k + candidate),
            trace=data,
            turns=dict(
                bg=[dict(prompt_ids=[900001 + s], output_ids=[1, 2, 3, 4, 5]) for s in range(n)],
                append=dict(prompt_ids=[811111]),
            ),
            mixed=[dict(slots=[i], mixed_positions=[1]) for i in slots],
        )

    return record(False), record(True)


def _set(row, stream, field, value="different"):
    i = row["mixed"][stream]["slots"][0]
    if field in REPLAYS:
        row["trace"]["replay"][field][1][i] = value
    else:
        row["trace"]["layers"][1][field][i] = value


class TestDiagnosis(unittest.TestCase):
    def test_slots_history_and_repeatability_are_stream_specific(self):
        trace = [_pair(k, 3) for k in range(2)]
        for b, c in trace:
            _set(c, 0, "o_out")
            _set(b, 0, "local_o")
            _set(c, 1, "history")
            c["turns"]["bg"][2]["output_ids"][4] = 7
        trace[1][1]["mixed"][2]["mixed_positions"] = [2]
        result = diagnose(trace, 3)
        self.assertEqual(result["aligned_by_stream"], [2, 0, 1])
        self.assertEqual(result["missing_streams"], [1])
        self.assertEqual(result["paired"]["excluded"], {"different_kv": 2, "different_position": 1})
        self.assertEqual(result["paired"]["output_changed"], 1)
        self.assertEqual(result["first_stage_by_stream"], [{"1.o_out": 2}, {}, {}])
        self.assertEqual(result["repeatable_differences"], [0])
        self.assertEqual(result["native_repeat"]["aligned"], 3)
        self.assertEqual(result["candidate_repeat"]["aligned"], 2)
        self.assertEqual(result["candidate_repeat"]["changed"], 0)
        self.assertEqual(result["replay"]["o_out"]["same_shape_matches"], 2)
        encoded = json.dumps(result)
        for private in ("900001", "811111", "0" * 64):
            self.assertNotIn(private, encoded)

    def test_repeated_differences_need_same_input_and_stable_within_path(self):
        trace = [_pair(k, 3) for k in range(4)]
        for k, (b, c) in enumerate(trace):
            for s in range(3):
                _set(c, s, "written")
            for row in (b, c):
                _set(row, 0, "history", f"history-{k}")
        _set(trace[-1][0], 1, "qkv_in")
        trace[1][1]["turns"]["bg"][2]["output_ids"][3] = 12
        result = diagnose(trace, 3)
        self.assertEqual(result["paired"]["state_changed"], 12)
        self.assertEqual(result["native_repeat"]["pairs"], 6)
        self.assertEqual(result["native_repeat"]["excluded"], {"different_kv": 6})
        self.assertEqual(result["native_repeat"]["missing_streams"], [0])
        self.assertEqual(result["native_repeat"]["changed"], 3)
        self.assertEqual(result["candidate_repeat"]["output_changed"], 3)
        self.assertEqual(result["repeatable_differences"], [])

    def test_first_difference_needs_distinct_final_output_and_stable_native_replay(self):
        for label in ("S", "M", "OS", "OM"):
            with self.subTest(label=label):
                b, c = _pair(0, 5, label)
                for s in (0, 1, 2):
                    _set(c, s, "gate_up_out")
                    _set(b, s, "S")
                _set(c, 0, "mlp_out")
                _set(c, 1, "mlp_out")
                _set(b, 1, "repeat_mlp")
                _set(b, 0, "decode_mlp")
                _set(c, 3, "o_out")
                _set(b, 3, "local_o")
                _set(c, 4, "o_in")
                _set(c, 4, "o_out")
                _set(b, 4, "local_o")
                result = diagnose([(b, c)], 5)["replay"]
                m, o = result["mlp_out"], result["o_out"]
                self.assertEqual(m["skipped"], {"unstable_repeat": 1, "same_output": 1})
                self.assertEqual(m["matches"], {"S": 1, "decode_mlp": 1, "local_mlp": 0})
                self.assertEqual(m["same_shape_matches"], 1 if label in ("S", "OS") else None)
                self.assertEqual(o["eligible"], 1)
                self.assertEqual(o["same_shape_matches"], 1 if label in ("S", "M") else None)

    def test_tail_hidden_after_first_token_difference_is_not_evidence(self):
        trace = [_pair(k, FOCUS + 1) for k in range(2)]
        for b, c in trace:
            c["trace"]["tail"]["hidden"][2] = "different"
        trace[1][1]["turns"]["bg"][FOCUS]["output_ids"][2] = 9
        result = diagnose(trace, FOCUS + 1)
        self.assertEqual(result["paired"]["later_changed"], 1)
        self.assertEqual(result["changed_by_stream"][FOCUS], 2)
        self.assertEqual(result["candidate_repeat"]["later_changed"], 0)
        self.assertEqual(result["repeatable_differences"], [])
