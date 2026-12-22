# SPDX-License-Identifier: Apache-2.0
"""Find recurrences of G4H background outputs in verified trials, including native runs at other loads."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import g3_verify
import g4h_verify
from g1_verify import require
from g2_verify import INVALID


def _snapshot(item):
    """Keep checked prompt identities and exact output tokens in memory only."""
    t, turns = item["summary"], item["turns"]
    rows = item["mixed"]
    require(
        len(rows) == len(turns["bg"]) == t["background"]
        and all(len(r["slots"]) == len(r["mixed_positions"]) == 1 for r in rows)
        and sorted(r["slots"][0] for r in rows) == list(range(len(rows))),
        "Expected verified mixed positions and runner slots",
    )
    return dict(
        trial=t["index"],
        cell=t["cell"],
        pair=t["pair"],
        input=t["g4c_stream"],
        arm=t["g4f_arm"],
        mode=t["mode"],
        suffix=t["suffix"],
        background=t["background"],
        append=turns["append"]["prompt_sha256"],
        prompts=[r["prompt_sha256"] for r in turns["bg"]],
        outputs=[tuple(r["output_ids"]) for r in turns["bg"]],
        positions=[r["mixed_positions"][0] for r in rows],
        slots=[r["slots"][0] for r in rows],
        before=[r["before_send"] for r in rows],
    )


def _first(x, y):
    require(len(x) == len(y), "Inconsistent output lengths")
    return next((i for i, (a, b) in enumerate(zip(x, y)) if a != b), None)


def _context(ref, other):
    """Compare actual decode inputs before the mixed output, using stream indices in client order."""
    require(ref["prompts"] == other["prompts"] and ref["append"] == other["append"], "Different group inputs")
    positions, slots, histories, early = [], [], [], []
    for i, (x, y) in enumerate(zip(ref["outputs"], other["outputs"])):
        p, q = ref["positions"][i], other["positions"][i]
        if p != q:
            positions.append(i)
        if ref["slots"][i] != other["slots"][i]:
            slots.append(i)
        # Separate output differences on the common prefix from a length change alone.
        first = _first(x, y)
        if first is not None and first < min(p, q):
            histories.append(i)
            if first < min(ref["before"][i], other["before"][i]):
                early.append(i)
    return dict(
        shifted_positions=positions,
        shifted_slots=slots,
        changed_history=histories,
        changed_before_send=early,
        same_mixed_inputs_and_order=not (positions or slots or histories),
    )


def _controls(candidate, base, stream, runs):
    """Keep B1/R separate from native A, split runs and other shapes. Never pool different loads."""
    records = {}
    for run in runs:
        same_cell = run["cell"] == candidate["cell"]
        if same_cell and run["pair"] == candidate["pair"]:
            continue
        if (
            run["input"] != candidate["input"]
            or stream >= run["background"]
            or run["prompts"][stream] != candidate["prompts"][stream]
        ):
            continue
        same_append = run["append"] == candidate["append"]
        if same_cell and not same_append:
            continue
        key = f"{run['suffix']}x{run['background']}/{run['arm']}/{run['mode']}"
        bucket = records.setdefault(
            key, dict(same_cell=same_cell, trials=[], same_position=[], matches=[], same_site=[])
        )
        trial = run["trial"]
        bucket["trials"].append(trial)
        position = run["positions"][stream] == candidate["positions"][stream]
        if position:
            bucket["same_position"].append(trial)
        output = run["outputs"][stream]
        if output == candidate["outputs"][stream]:
            bucket["matches"].append(
                dict(
                    trial=trial,
                    same_position=position,
                    same_slot=run["slots"][stream] == candidate["slots"][stream],
                    same_append=same_append,
                )
            )
        elif _first(base["outputs"][stream], output) == _first(base["outputs"][stream], candidate["outputs"][stream]):
            # Same first differing index relative to this group's native reference, different full trajectory.
            bucket["same_site"].append(trial)
    return records


def _cases(groups):
    runs = sorted((r for g in groups for r in g.values()), key=lambda r: r["trial"])
    cases = []
    for group in groups:
        base, repeat = group["B1"], group["R"]
        for arm in ("A", "E"):
            candidate = group[arm]
            changed = []
            for i, ref in enumerate(base["outputs"]):
                if ref != repeat["outputs"][i] or ref == candidate["outputs"][i]:
                    continue
                changed.append(
                    dict(
                        stream=i,
                        first_output=_first(ref, candidate["outputs"][i]),
                        positions={k: r["positions"][i] for k, r in group.items()},
                        slots={k: r["slots"][i] for k, r in group.items()},
                        controls=_controls(candidate, base, i, runs),
                    )
                )
            if changed:
                cases.append(
                    dict(
                        **{
                            k: candidate[k]
                            for k in ("cell", "pair", "input", "trial", "arm", "mode", "suffix", "background")
                        },
                        trials={k: r["trial"] for k, r in group.items()},
                        vs_candidate={k: _context(candidate, r) for k, r in group.items() if k != arm},
                        streams=changed,
                    )
                )
    return cases


class Audit(g4h_verify.Audit):
    def __init__(self, out):
        super().__init__(out)
        self.timed = []

    def summarize(self, groups):
        result = super().summarize(groups)
        self.timed.extend({arm: _snapshot(item) for arm, item in group.items()} for group in groups[1:])
        return result

    def finish(self):
        report = super().finish()
        cases = _cases(self.timed)
        counts = Counter()
        for event in cases:
            counts[event["cell"], event["arm"]] += len(event["streams"])
        for cell in report["cells"]:
            for arm, expected in cell["events"]["native_agree"].items():
                require(counts[cell["cell"], arm] == expected["changed"], "Divergence count changed during review")
        report["cases"] = cases
        return report


def review(out):
    report = g3_verify.verify(out, audit_type=Audit)
    if report["status"] not in ("G4H_PASS", "G4H_REVIEW"):
        return dict(status="G4H_FAIL", failed_stage=list(report["errors"]))
    try:
        original = json.loads((out / "summary.json").read_text())
        cases = report.pop("cases")
        rebuilt = json.loads(json.dumps(g4h_verify.compact(report), allow_nan=False))
        require(original == rebuilt, "Summary mismatch")
    except INVALID:
        return dict(status="G4H_FAIL", failed_stage=["summary"])
    return dict(
        status=report["status"],
        summary_verified=True,
        trials_completed=report["trials_completed"],
        changed_streams=sum(len(c["streams"]) for c in cases),
        cases=cases,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path, help="Original G4H directory with config.json, summary.json and C/")
    result = review(parser.parse_args().run_dir)
    print(json.dumps(result, allow_nan=False, separators=(",", ":")))
    raise SystemExit(0 if result.get("summary_verified") else 1)
