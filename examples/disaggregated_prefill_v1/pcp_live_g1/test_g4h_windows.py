# SPDX-License-Identifier: Apache-2.0
"""Check G4H short-window controls with independent pre-injection speeds and known delays."""

from itertools import combinations
from unittest import TestCase

from g4g_windows import TPOT, windows


def _fixtures():
    labels = ("B1", "R", "E", "A")
    groups = [{}]  # Exclude warmup.
    contrasts = {f"{a}_vs_{b}": dict(rows=[dict(excluded=None) for _ in range(4)]) for a, b in combinations(labels, 2)}
    for i in range(4):
        group = {}
        order = labels[i:] + labels[:i]
        delays = (8, 12, (4, 10, 12, 14)[i], (12, 8, 9, 7)[i])
        for label, base, delay in zip(labels, (2, 4, 5, 6), delays):
            times = [(j * base + (delay if j >= 32 else 0)) * 1_000_000 for j in range(128)]
            group[label] = dict(
                summary=dict(index=i * 4 + order.index(label), g4c_stream=i % 2 + 1),
                measurement=dict(metrics={TPOT: times[-1] / 127e6}),
                turns=dict(
                    append=dict(send_ns=times[31] + 1, first_ns=times[32] - 1),
                    bg=[dict(chunks=[[t, 1] for t in times])],
                ),
            )
        groups.append(group)
    return groups, contrasts


class TestG4HWindows(TestCase):
    def test_adjusted_triples_preserve_the_actual_four_arm_order(self):
        groups, contrasts = _fixtures()
        contrasts["B1_vs_E"]["rows"][0]["excluded"] = "different_position"
        contrasts["E_vs_A"]["rows"][3]["excluded"] = "background_changed"
        e = windows(groups, contrasts, adjusted=True)["native_mean_vs_E"]
        a = windows(groups, contrasts, candidate="A", adjusted=True)["native_mean_vs_A"]
        self.assertEqual(e["all"]["mean_gap_delta_ms"], [2] * 4)
        self.assertEqual(
            e["all"]["adjusted_8gap"],
            dict(pairs=[1, 2, 3, 4], deltas_ms=[-6, 0, 2, 4], valid=4, lower=1, mean_ms=0, median_ms=1),
        )
        self.assertEqual(e["matched"]["adjusted_8gap"]["pairs"], [2, 3, 4])
        self.assertEqual(a["matched"]["adjusted_8gap"]["deltas_ms"], [2, -2, -1, -3])
        self.assertEqual(a["by_input"]["1"]["adjusted_8gap"]["mean_ms"], 0.5)
        self.assertEqual(a["by_half"][1]["adjusted_8gap"]["lower"], 2)
        for arm, expected in ((e, [3, 2, 1, 4]), (a, [4, 3, 2, 1])):
            self.assertEqual([r["adjusted_8gap"]["pairs"][0] for r in arm["by_e_slot"]], expected)
        legacy = windows(groups, contrasts)["native_mean_vs_E"]
        self.assertNotIn("adjusted_8gap", legacy["all"])
        self.assertEqual([r["groups"] for r in legacy["by_e_slot"]], [1, 1, 2])

    def test_merged_chunk_preserves_group_and_masks_only_affected_comparisons(self):
        groups, contrasts = _fixtures()
        chunks = groups[3]["A"]["turns"]["bg"][0]["chunks"]
        chunks[31:33] = [[chunks[32][0], 2]]
        contrasts["R_vs_A"]["rows"][2]["excluded"] = "missing_timing"
        result = windows(groups, contrasts, candidate="A", adjusted=True)
        self.assertEqual(result["coverage"]["A"]["missing_groups"], [3])
        self.assertEqual(result["B1_vs_R"]["all"]["adjusted_8gap"]["mean_ms"], 4)
        a = result["native_mean_vs_A"]
        self.assertEqual(
            a["all"]["adjusted_8gap"],
            dict(pairs=[1, 2, 3, 4], deltas_ms=[2, -2, None, -3], valid=3, lower=None, mean_ms=None, median_ms=None),
        )
        self.assertEqual(a["matched"]["adjusted_8gap"]["mean_ms"], -1)
        self.assertEqual(a["by_half"][0]["adjusted_8gap"]["lower"], 1)
