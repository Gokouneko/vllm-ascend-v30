# SPDX-License-Identifier: Apache-2.0
"""Reconstruct the mixed-step decision, helper acknowledgement, projections and paired timings for G4H."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from itertools import combinations
from pathlib import Path
from statistics import median

import g3_verify
import g4f_verify
import g4h_events
import g4h_plan
import g4h_runtime
from g1_verify import require
from g4_verify import check_decision
from g4g_windows import windows
from g22_plan import trial_dir


def _split(t):
    # Expected experimental paths, independent of the decision function used by the two ranks.
    return t["g4f_arm"] == "E" or (t["g4f_arm"] == "A" and (t["suffix"], t["background"]) == (4096, 8))


def _resolve(folder, worker, summary):
    """Verify the on-disk AUTO request before resolving it to a physical execution for the G4F audit."""
    expected = g4h_runtime.decide(
        summary["g4f_arm"], prefix=8192, suffix=summary["suffix"], decodes=summary["background"], block=128, ready=True
    )
    entry = check_decision(folder, summary, worker, expected)
    fields = g4h_runtime.fields(summary, expected)
    require(
        (expected["mode"] == "C") == _split(summary)
        and all(entry.get(k) == worker.get(k) == v for k, v in fields.items())
        and ("row_plan" in entry) == _split(summary)
        and all(
            entry[k] == worker[k] for k in ("phase", "g4_label", "scheduled", "prompt_sha256", "suffix_ids_sha256")
        ),
        "G4H admission evidence does not match actual execution",
    )
    summary.update(mode=expected["mode"], append_arm=fields["append_arm"])


def _routes(groups):
    result = {}
    for label in ("E", "A"):
        items = [group[label]["summary"] for group in groups[1:]]
        waits = [t["admission_wait_ms"] for t in items if t["mode"] == "C"]
        result[label] = dict(
            modes=Counter(t["mode"] for t in items),
            reasons=Counter(t["decision"]["reason"] for t in items),
            median_wait_ms=median(waits) if waits else None,
            max_wait_ms=max(waits, default=None),
            trials=[t["index"] for t in items],
            wait_ms=[t["admission_wait_ms"] for t in items],
        )
    return result


class Audit(g4f_verify.Audit):
    version = "G4H"
    schedule = g4h_plan
    contrasts = tuple(combinations(g4h_plan.ARMS, 2))

    def _observe(self, turns, worker, summary):
        if summary["mode"] != "AUTO":
            require("g4h" not in worker and "admission_wait_ms" not in worker, "Unexpected routing on a native control")
            return super()._observe(turns, worker, summary)
        _resolve(trial_dir(self.root, summary), worker, summary)
        # The inherited receipt check deliberately rejects unaudited route choices. Keep the raw worker intact.
        physical = dict(worker)
        del physical["decision"]
        self._observe_execution(turns, physical, summary)

    def summarize(self, groups):
        result = super().summarize(groups)
        contrasts = result["contrasts"]
        result.update(
            routes=_routes(groups),
            events=g4h_events.compare(groups),
            windows=windows(groups, contrasts, adjusted=True),
            auto_windows=windows(groups, contrasts, candidate="A", adjusted=True),
        )
        return result

    def expected_splits(self):
        return sum(_split(t) for t in self.sequence)


def verify(out):
    return g3_verify.verify(out, audit_type=Audit)


def compact(report):
    result = g4f_verify.compact(report)
    for row, cell in zip(result["cells"], report.get("cells", [])):
        row.update({k: cell[k] for k in ("routes", "events", "windows", "auto_windows")})
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--compact", action="store_true")
    args = parser.parse_args()
    result = verify(args.run_dir)
    print(json.dumps(compact(result) if args.compact else result, allow_nan=False, separators=(",", ":")))
    raise SystemExit(0 if result["status"] == "G4H_PASS" else 1)
