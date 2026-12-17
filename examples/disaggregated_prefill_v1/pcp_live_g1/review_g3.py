# SPDX-License-Identifier: Apache-2.0
"""Locate the first divergent greedy outputs in verified G3 trials without exporting tokens."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from itertools import combinations
from pathlib import Path

import g3_verify
from g1_verify import TURNS, require
from g2_audit import compare_rows
from g2_verify import INVALID, _match, _read
from g22_verify import _read_trial


def _possible(edges, stream, slot):
    """Reject locally plausible stream assignments that would strand another stream."""
    forced = edges.copy()
    forced[stream] = [slot]
    try:
        _match(forced, "mixed decode rows")
    except ValueError:
        return False
    return True


def _mixed(turns, worker, *, include_slots=False):
    """Match the previous token and sampled top-1 jointly, allowing arbitrary runner permutations."""
    send = turns["append"]["send_ns"]
    before = [sum(n for t, n in row["chunks"] if t < send) for row in turns["bg"]]
    edges = []
    for row, count in zip(turns["bg"], before):
        ids = row["output_ids"]
        slots = []
        for j, length in enumerate(worker["decode_lengths"]):
            # The input at length - 1 generates the output at length. READY guarantees count > 0.
            pos = length - row["prompt_tokens"]
            if count <= pos < len(ids) and ids[pos - 1] == worker["decode_ids"][j] and ids[pos] == worker["top1"][j]:
                slots.append(j)
        edges.append(slots)
    result = []
    for i, slots in enumerate(edges):
        prefix = turns["bg"][i]["prompt_tokens"]
        # Equal matching positions imply interchangeable slots with identical length and token pair.
        candidates = {worker["decode_lengths"][j] - prefix: j for j in slots}
        positions = sorted(p for p, j in candidates.items() if len(candidates) == 1 or _possible(edges, i, j))
        require(positions, "Cannot reconstruct a mixed output position")
        result.append(dict(before_send=before[i], mixed_positions=positions, ambiguous=len(positions) > 1))
        if include_slots:
            # Equal lengths can make positions unique even with multiple interchangeable runner rows.
            result[-1]["slots"] = [j for j in slots if worker["decode_lengths"][j] - prefix in positions]
    return result


def _relation(position, row):
    if row["ambiguous"]:
        return "ambiguous"
    mixed = row["mixed_positions"][0]
    return "before" if position < mixed else "at" if position == mixed else "after"


def _contrast(pairs):
    """Group identical first differences, retaining the two trial indices in comparison order."""
    targets = {turn: {} for turn in TURNS}
    background = {}
    count = different = 0
    for left, right in pairs:
        count += 1
        pair = [left["index"], right["index"]]
        changes = compare_rows(left["turns"], right["turns"])["mismatches"]
        different += bool(changes)
        for change in changes:
            turn, i, pos = change["turn"], change["index"], change["position"]
            if turn != "bg":
                field = "input" if change["field"] == "prompt_ids" else "output"
                targets[turn].setdefault((field, pos), []).append(pair)
                continue
            require(change["field"] == "output_ids", "Cannot compare different background prompts")
            a, b = left["mixed"][i], right["mixed"][i]
            # Classify client receipt, never infer generation time from a delayed or merged event.
            arrival = ("neither_before", "left_before", "right_before", "both_before")[
                int(pos < a["before_send"]) + 2 * int(pos < b["before_send"])
            ]
            key = (pos, arrival, _relation(pos, a), _relation(pos, b))
            background.setdefault(i, {}).setdefault(key, []).append(pair)
    return dict(
        comparisons=count,
        differing=different,
        targets={
            turn: [dict(field=k, first=p, trials=ids) for (k, p), ids in groups.items()]
            for turn, groups in targets.items()
            if groups
        },
        bg={
            str(i): [
                dict(first=p, arrival=arrival, vs_mixed=[a, b], trials=ids)
                for (p, arrival, a, b), ids in sorted(groups.items())
            ]
            for i, groups in sorted(background.items())
        },
    )


def _comparisons(records, calibration):
    by_mode = {m: [t for t in records if t["mode"] == m] for m in ("B1", "C")}
    result = {}
    for mode, runs in by_mode.items():
        # Pair zero is calibration. Keep all comparisons involving it outside the measured repeats.
        pairs = ((runs[0], t) for t in runs[1:]) if calibration else combinations(runs[1:], 2)
        result[f"{mode}-{mode}"] = _contrast(pairs)
    paired = zip(by_mode["B1"], by_mode["C"])
    result["B1-C"] = _contrast((a, b) for a, b in paired if (a["pair"] == 0) == calibration)
    return result


def _stream11(records, classes):
    """Compare full greedy trajectories only for identical inputs, sharing class numbers across cells."""
    trials = []
    measured = {"B1": Counter(), "C": Counter()}
    for t in records:
        row = t["turns"]["bg"][11]
        key = (tuple(row["prompt_ids"]), tuple(row["output_ids"]))
        number = classes.setdefault(key, len(classes) + 1)
        if t["pair"]:
            measured[t["mode"]][str(number)] += 1
        trials.append(dict(trial=t["index"], mode=t["mode"], pair=t["pair"], trajectory=number, **t["mixed"][11]))
    return dict(trials=trials, measured_counts=measured)


def _branches(classes):
    branches = []
    for ((prompt, left), a), ((other, right), b) in combinations(classes.items(), 2):
        if prompt == other:
            position = next(i for i, (x, y) in enumerate(zip(left, right)) if x != y)
            branches.append(dict(trajectories=[a, b], first=position))
    return branches


def review(out: Path, *, all_cells=False):
    """Keep the original G3 status. Only completed, verified runs are eligible for diagnosis."""
    report = g3_verify.verify(out)
    require(report["status"] in ("G3_PASS", "G3_REVIEW"), "G3 verification failed")
    audit = g3_verify.Audit(out)
    resident = _read(audit.root / "warm_helper.json")
    classes, cells = {}, []
    for cell in report["cells"]:
        if not all_cells and cell["status"] != "REVIEW":
            continue
        config = dict(audit.config, background=cell["background"])
        records = []
        for trial in audit.sequence[cell["first_trial"] : cell["last_trial"] + 1]:
            turns, arm, _ = _read_trial(audit.root, trial, config, audit.plan, resident)
            records.append(dict(**trial, turns=turns, mixed=_mixed(turns, arm["worker"])))
        result = {k: cell[k] for k in ("cell", "suffix", "background", "status")}
        result.update(calibration=_comparisons(records, True), measured=_comparisons(records, False))
        if cell["background"] > 11:
            result["bg11"] = _stream11(records, classes)
        cells.append(result)
    return dict(
        status=report["status"],
        cells_total=len(report["cells"]),
        scope="all" if all_cells else "REVIEW",
        legend=dict(
            first="Zero-based first difference. Missing streams matched.",
            arrival="SSE receipt strictly before each side's append send, in trial order.",
            vs_mixed="First difference relative to the possible mixed-step output, in trial order.",
            calibration="Pair 0 and its same-mode comparisons to measured repeats.",
        ),
        bg11_branches=_branches(classes),
        cells=cells,
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path, help="Original G3 output directory with config.json and C/")
    parser.add_argument("--all-cells", action="store_true", help="Include OK and INCOMPLETE cells")
    args = parser.parse_args(argv)
    try:
        result = review(args.run_dir, all_cells=args.all_cells)
    except INVALID:
        # Verification errors may contain file paths or identifying request information.
        print(json.dumps(dict(error="Cannot verify or reread this G3 run")))
        return 1
    print(json.dumps(result, allow_nan=False, separators=(",", ":")))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
