# SPDX-License-Identifier: Apache-2.0
"""Compare G4I observations with the exact G4H trial 195 trajectory. CPU only, no token export."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import g3_verify
import g4h_verify
import g4i_verify
from g1_verify import require
from g2_verify import INVALID
from g4i_verify import FOCUS, POSITION, _pair
from review_g4h import _first, _snapshot


def _collect(path, verifier):
    """Reuse both complete audits and retain only the requested timed groups in memory."""
    selected = []

    class Audit(verifier.Audit):
        def summarize(self, groups):
            stats = super().summarize(groups)
            for group in groups[1:]:
                if verifier is g4i_verify or group["E"]["summary"]["index"] == 195:
                    selected.append({k: _snapshot(item) for k, item in group.items()})
            return stats

    report = g3_verify.verify(path, audit_type=Audit)
    require(report["status"] in (f"{Audit.version}_PASS", f"{Audit.version}_REVIEW"), "Raw evidence failed audit")
    saved = json.loads((path / "summary.json").read_text())
    require(
        json.loads(json.dumps(verifier.compact(report), allow_nan=False)) == saved,
        "Saved summary does not match raw evidence",
    )
    return report, selected


def _reference(group):
    original = group["E"]
    base = group["B1"]["outputs"][FOCUS]
    require(
        original["trial"] == 195
        and original["mode"] == "C"
        and original["pair"] == 16
        and (original["input"], original["suffix"], original["background"]) == (2, 4096, 16)
        and original["positions"][FOCUS] == POSITION
        and original["slots"][FOCUS] == 1
        and base == group["R"]["outputs"][FOCUS] == group["A"]["outputs"][FOCUS]
        and _first(base, original["outputs"][FOCUS]) == 69,
        "Expected G4H run 1, trial 195, stream 2",
    )
    return original, base


def _compare(group, measured):
    original, base = _reference(group)
    rows = []
    for triple in measured:
        for label in ("B1", "R", "E"):
            run = triple[label]
            require(
                run["input"] == original["input"]
                and run["suffix"] == original["suffix"]
                and run["background"] == original["background"]
                and run["mode"] == ("C" if label == "E" else "B1"),
                "Wrong replay input or path",
            )
            # _pair also checks append and all background prompts, plus each pre-mix history.
            context = _pair(original, run)
            same = context["first_output"] is None
            rows.append(
                dict(
                    trial=run["trial"],
                    pair=run["pair"],
                    arm=label,
                    position=run["positions"][FOCUS],
                    slot=run["slots"][FOCUS],
                    matches_195=same,
                    first_vs_original_native=_first(base, run["outputs"][FOCUS]),
                    **context,
                )
            )
    counts = {}
    for label in ("B1", "R", "E"):
        selected = [r for r in rows if r["arm"] == label]
        at_target = [r for r in selected if r["both_at_34"]]
        counts[label] = dict(
            trials=len(selected),
            full_matches=sum(r["matches_195"] for r in selected),
            at_34=len(at_target),
            matches_at_34=sum(r["matches_195"] for r in at_target),
            same_focus_input=sum(r["same_focus_input"] for r in at_target),
            same_slot_at_34=sum(r["same_slot"] for r in at_target),
            matches_at_34_slot_1=sum(r["matches_195"] and r["same_slot"] for r in at_target),
            same_batch=sum(r["same_batch"] for r in at_target),
            matches_same_batch=sum(r["same_batch"] and r["matches_195"] for r in at_target),
        )
    return dict(reference_trial=195, stream=FOCUS, counts=counts, rows=rows)


def compare(out, g4h):
    stage = "g4h"
    try:
        source, (group,) = _collect(g4h, g4h_verify)
        stage = "g4i"
        current, measured = _collect(out, g4i_verify)
        stage = "inputs"
        require(source["seed"] == current["seed"], "Different input seeds")
        result = _compare(group, measured)
        return dict(
            status=current["status"],
            reference_status=source["status"],
            summaries_verified=True,
            cell=current["cells"][0],
            **result,
        )
    except INVALID:
        return dict(status="G4I_COMPARE_FAIL", failed_stage=stage, summaries_verified=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--g4h", type=Path, required=True, help="Original G4H run 1 directory")
    args = parser.parse_args()
    result = compare(args.run_dir, args.g4h)
    print(json.dumps(result, allow_nan=False, separators=(",", ":")))
    raise SystemExit(0 if result["summaries_verified"] else 1)
