# SPDX-License-Identifier: Apache-2.0
"""Recheck ambiguous mixed decode rows in a G5.8 archive without exporting logits, digests or tokens."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import g53_verify
import g58_verify
from g1_verify import require
from g2_verify import _read
from g5_plan import trials
from g58_plan import GATES, MASKS

OUTCOMES = ("equal", "different", "position_changed", "history_changed", "ambiguous_position", "ambiguous_logits")


def _rows(data):
    # Keep multiplicities, pair each score vector with its inputs, and omit the final append row.
    return Counter(zip(*data["decode_inputs"], data["decode_top1"], data["mixed"][:-1]))


def _outcome(left, right, stream):
    # Every candidate slot must participate in at least one complete assignment (g51_steps.candidates).
    a, b = left["steps"][stream], right["steps"][stream]
    x = {entry["position"] for entry in a}
    y = {entry["position"] for entry in b}
    if x.isdisjoint(y):
        return "position_changed"
    if len(x | y) != 1:
        return "ambiguous_position"
    position = next(iter(x))
    if left["prompts"][stream] != right["prompts"][stream] or (
        left["outputs"][stream][:position] != right["outputs"][stream][:position]
    ):
        return "history_changed"
    # Assignments from separate executions are independent. A shared possibility alone proves nothing.
    first = {left["mixed"][entry["slot"]] for entry in a}
    second = {right["mixed"][entry["slot"]] for entry in b}
    if len(first | second) == 1:
        return "equal"
    return "different" if first.isdisjoint(second) else "ambiguous_logits"


def _pair(left, right, previous):
    require(previous["trials"] == [left["trial"], right["trial"]], "Unexpected G5.8 trial pair")
    results = {name: [] for name in OUTCOMES}
    for stream in range(len(left["steps"])):
        results[_outcome(left, right, stream)].append(stream)
    skipped = previous["incomparable_decode_streams"]
    return dict(
        trials=previous["trials"],
        decode_rows_equal_unordered=_rows(left) == _rows(right),
        previously_incomparable=skipped,
        recovered_equal=[i for i in skipped if i in results["equal"]],
        recovered_different=[i for i in skipped if i in results["different"]],
        **results,
    )


def review(root):
    # The verifier checks the size, digest and greedy winner for every physical decode row.
    summary = g58_verify.verify(root)
    require(summary == _read(root / "summary.json"), "Rebuilt G5.8 summary differs from the saved summary")
    spec = _read(root / "plan.json")
    sequence = trials(spec)
    residents, cases, totals = {}, [], Counter()
    for i, case in enumerate(summary["cases"]):
        group = sequence[i * len(MASKS) : (i + 1) * len(MASKS)]
        data = {t["arm"]: g53_verify._capture(root, spec, t, residents) for t in group if GATES[t["arm"]] != "original"}
        comparisons = {}
        for name, previous in case["comparisons"].items():
            a, b = name.split("_vs_")
            if a not in data or b not in data:
                continue
            pair = comparisons[name] = _pair(data[a], data[b], previous)
            totals["pairs"] += 1
            totals["observations"] += spec["background"]
            totals["decode_rows_equal_unordered"] += int(pair["decode_rows_equal_unordered"])
            for key in (*OUTCOMES, "previously_incomparable", "recovered_equal", "recovered_different"):
                totals[key] += len(pair[key])
        require(len(comparisons) == 7, "Incomplete G5.8 candidate comparisons")
        cases.append(dict(owner=case["owner"], suffix=case["suffix"], comparisons=comparisons))
    totals["unresolved"] = totals["observations"] - totals["equal"] - totals["different"]
    return dict(summary_verified=True, status=summary["status"], totals=totals, cases=cases)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--out", type=Path, help="New JSON path. Defaults to stdout.")
    args = parser.parse_args()
    if args.out is not None and args.out.exists():
        parser.error("Output already exists. Choose a new file.")
    try:
        data = json.dumps(review(args.root), allow_nan=False, indent=2)
        if args.out is None:
            print(data)
        else:
            with args.out.open("x") as output:
                print(data, file=output)
    except (OSError, ValueError, KeyError, TypeError, IndexError, OverflowError) as exc:
        parser.exit(1, f"G5.8 review failed ({type(exc).__name__}). Check the archive, summary and output file.\n")


if __name__ == "__main__":
    main()
