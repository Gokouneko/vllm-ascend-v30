# SPDX-License-Identifier: Apache-2.0
"""Check rotation, isolation and accounting of diagnostic arms."""

import sys
import tempfile
import unittest
from collections import Counter, defaultdict
from contextlib import redirect_stderr
from io import StringIO
from unittest.mock import patch

import g530_verify as verify
import launch_g5
from g5_plan import trials
from g530_plan import DEVICE_STAGES, selected_layers
from test_launch_g1 import SHADOW


def _receipt(layers):
    return dict(
        mixed_ms=40,
        g515=dict(method="gather", kv_calls=28, kv_syncs=56, kv_exchange_ms=13),
        g530=dict(
            layers=layers,
            kv_calls=28,
            kv_outer_ms=37,
            kv_pre_sync_ms=23,
            device_ms={name: [0.5] * len(layers) for name in DEVICE_STAGES},
        ),
    )


class TestG530(unittest.TestCase):
    def test_only_one_early_repeat_per_deployment(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(sys, "path", sys.path[:]):
            args = ["--dry-run", "--out", tmp, "--model", "/local/qwen", "--exp-dir", str(SHADOW)]
            with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
                launch_g5.parse([*args, "--g526", "--g530-profile"])
            for chunks in ("1", "2"):
                base = [*args, "--g527", "--chunks", chunks]
                original = vars(launch_g5.parse(base))
                spec = vars(launch_g5.parse([*base, "--g530-profile"]))
                self.assertNotIn("g530_profile", original)
                self.assertEqual(trials(spec), trials(original))
                chosen = defaultdict(list)
                slots = defaultdict(Counter)
                warm = []
                for t in trials(spec):
                    self.assertFalse(selected_layers(original, t))
                    sample = selected_layers(spec, t)
                    if not sample:
                        continue
                    self.assertFalse(t["prefix_audit"])
                    self.assertEqual(t["prefix_phase"], "prime")
                    if t["warmup"]:
                        warm.append(t["owner"])
                        continue
                    self.assertIn(len(sample), (4, 5))
                    chosen[t["owner"]].extend(sample)
                    slots[t["owner"]][t["slot"]] += 1
                self.assertEqual(sorted(warm), [4, 7])
                for owner in (4, 7):
                    self.assertEqual(sorted(chosen[owner]), list(range(28)))
                    self.assertEqual(slots[owner], {"early1": 3, "early2": 3})

    def test_clock_consistency_and_control_isolation(self):
        chosen = [0, 6, 12, 18, 24]
        row = _receipt(chosen)
        self.assertEqual(verify._check(row, chosen)["kv_other_ms"], 1)
        with self.assertRaisesRegex(ValueError, "control"):
            verify._check(row, [])
        with self.assertRaisesRegex(ValueError, "probe"):
            verify._check(row, [2, 8, 14, 20, 26])
        with self.assertRaisesRegex(ValueError, "probe"):
            verify._check(dict(row, g530=None), chosen)
        for field, value in (
            ("kv_pre_sync_ms", 25),
            ("kv_outer_ms", 45),
            ("kv_outer_ms", float("nan")),
            ("kv_calls", 27),
            ("device_ms", {}),
        ):
            with self.subTest(field=field), self.assertRaises(ValueError):
                verify._check(dict(row, g530=dict(row["g530"], **{field: value})), chosen)
        row["g530"]["device_ms"]["attention"][0] = float("inf")
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            verify._check(row, chosen)

    def test_same_layers_and_correct_denominators(self):
        sample = verify._check(_receipt([0, 6, 12, 18, 24]), [0, 6, 12, 18, 24])

        def arm(steps, observed, plain):
            return dict(
                probe=dict.fromkeys(verify.METRICS, observed),
                control=dict.fromkeys(verify.METRICS, plain),
                steps=[[sample] * 4 for _ in range(steps)],
            )

        block = verify._summary([dict(single=arm(1, 100, 99), chunked=arm(2, 140, 125))])
        self.assertEqual(block["control"]["mixed_ms"]["median_delta"], 26)
        self.assertEqual(block["probe"]["mixed_ms"]["median_delta"], 40)
        self.assertEqual(block["probe_minus_control"]["chunked"]["mixed_ms"]["median_delta"], 15)
        for rank in block["by_rank"].values():
            self.assertEqual(rank["host_ms"]["kv_pre_sync_ms"]["median_delta"], 23)
            self.assertEqual(rank["device_per_sampled_layer_ms"]["attention"]["median_delta"], 0.5)
        self.assertEqual(verify._paired([(1, None), (None, 2)])["n"], 0)
