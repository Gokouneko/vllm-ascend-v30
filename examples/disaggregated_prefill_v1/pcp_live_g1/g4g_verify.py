# SPDX-License-Identifier: Apache-2.0
"""Validate a G4G run or recover the same token windows and output controls from a raw G4F directory."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import g3_verify
import g4f_metrics
import g4f_verify
import g4g_events
import g4g_plan
from g4g_windows import windows


class ReviewG4F(g4f_verify.Audit):
    def summarize(self, groups):
        result = super().summarize(groups)
        comparisons = dict(result["contrasts"])
        # G4F has no published R/E comparison. Do not modify its original exclusions, status or totals.
        if "R_vs_E" not in comparisons:
            comparisons["R_vs_E"] = g4f_metrics.contrast(groups, ("R", "E"), pairs=self.schedule.PAIRS)
        result.update(windows=windows(groups, comparisons), events=g4g_events.compare(groups))
        return result


class Audit(ReviewG4F):
    version = "G4G"
    schedule = g4g_plan
    contrasts = (("B1", "R"), ("B1", "E"), ("R", "E"))


def verify(out, *, g4f=False):
    return g3_verify.verify(out, audit_type=ReviewG4F if g4f else Audit)


def compact(report):
    result = g4f_verify.compact(report)
    for row, cell in zip(result["cells"], report.get("cells", [])):
        row.update(windows=cell["windows"], events=cell["events"])
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--g4f", action="store_true", help="Re-read all original G4F requests and worker receipts")
    parser.add_argument("--compact", action="store_true")
    args = parser.parse_args()
    result = verify(args.run_dir, g4f=args.g4f)
    print(json.dumps(compact(result) if args.compact else result, allow_nan=False, separators=(",", ":")))
    raise SystemExit(0 if result["status"].endswith("_PASS") else 1)
