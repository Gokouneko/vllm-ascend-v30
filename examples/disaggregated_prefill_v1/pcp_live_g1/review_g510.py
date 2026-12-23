# SPDX-License-Identifier: Apache-2.0
"""Decompose G5.10 background TPOT and session time from verified client traces on CPU."""

from __future__ import annotations

import argparse
import json
from math import isclose
from pathlib import Path
from statistics import mean

import g5_verify
import g59_verify
import g510_verify
from g1_verify import require
from g2_metrics import _stream
from g2_verify import _read
from g5_plan import trials

BACKGROUND = (
    "bg_peak_mean_ms",
    "bg_peak_contribution_ms",
    "bg_other_contribution_ms",
    "bg_pre_mean_ms",
    "bg_post_mean_ms",
)
REUSE = ("reuse_ttft_ms", "reuse_after_first_ms", "session_ms")


def _outside(intervals, send, first):
    before = [(b - a) / 1e6 for a, b in intervals if b <= send]
    after = [(b - a) / 1e6 for a, b in intervals if a >= first]
    return mean(before) if before else None, mean(after) if after else None


def decompose(turns):
    """Use each stream's own full peak gap and normalize both components by its token count minus one."""
    prime, append, reuse = (turns[key] for key in ("prime", "append", "reuse"))
    send, first = append["send_ns"], append["first_ns"]
    require(
        turns["bg"]
        and prime["send_ns"]
        <= prime["last_ns"]
        <= send
        < first
        <= reuse["send_ns"]
        <= reuse["first_ns"]
        <= reuse["done_ns"],
        "Invalid session timing",
    )
    result = dict(
        prime_to_last_ms=(prime["last_ns"] - prime["send_ns"]) / 1e6,
        between_turns_ms=(reuse["send_ns"] - prime["last_ns"]) / 1e6,
        reuse_ttft_ms=(reuse["first_ns"] - reuse["send_ns"]) / 1e6,
        reuse_after_first_ms=(reuse["done_ns"] - reuse["first_ns"]) / 1e6,
    )
    # If any stream coalesces tokens, preserve the four client durations and omit the entire token decomposition.
    if _stream(append)[0]["merged_chunks"]:
        return dict(result, **dict.fromkeys(BACKGROUND))
    values = []
    for row in turns["bg"]:
        info, intervals = _stream(row)
        require(row["first_ns"] < send < first < row["last_ns"], "Incomplete background coverage")
        if info["merged_chunks"]:
            return dict(result, **dict.fromkeys(BACKGROUND))
        peak = max(b - a for a, b in intervals if a < first and b > send) / 1e6
        total = (row["last_ns"] - row["first_ns"]) / 1e6
        count = info["n_tokens"] - 1
        values.append((peak, peak / count, (total - peak) / count, *_outside(intervals, send, first)))
    # Keep all streams equally weighted. An unavailable pre/post segment has no sample, not a zero-length gap.
    for key, column in zip(BACKGROUND, zip(*values)):
        result[key] = mean(column) if None not in column else None
    return result


def _case(root, spec, sequence, case):
    timing = {}
    for variant, arm in case["arms"].items():
        trial = sequence[arm["index"]]
        require(not trial["warmup"] and trial["variant"] == variant, "Unexpected trial in G5.10 review")
        _, turns = g5_verify.verify_trial(root, spec, trial)
        details = decompose(turns)
        recorded = arm["timing"]
        duration = sum(value for key, value in details.items() if key not in BACKGROUND)
        require(isclose(duration, recorded["session_ms"]), "Session time did not reconcile")
        if details["bg_peak_mean_ms"] is not None:
            tpot = details["bg_peak_contribution_ms"] + details["bg_other_contribution_ms"]
            require(isclose(tpot, recorded["bg_tpot_mean_ms"]), "Background TPOT did not reconcile")
        timing[variant] = {**recorded, **details}
    return dict(
        owner=case["owner"],
        suffix=case["suffix"],
        iteration=case["iteration"],
        order=sorted(timing, key=lambda key: case["arms"][key]["index"]),
        timing=timing,
        same_inputs={name: pair["same_inputs"] for name, pair in case["comparisons"].items()},
    )


def _paired(cases, left, right):
    name = f"{left}_vs_{right}"
    timing = {}
    for key in cases[0]["timing"][left]:
        values = []
        for case in cases:
            same = case["same_inputs"][name]
            if not same["append"] or (key in REUSE and not same["reuse"]):
                continue
            a, b = (case["timing"][arm][key] for arm in (left, right))
            if a is not None and b is not None:
                values.append((a, b))
        timing[key] = g59_verify._timing(values)
    return dict(timing=timing)


def _groups(cases, key):
    groups = {}
    for value in sorted({case[key] for case in cases}):
        block = [case for case in cases if case[key] == value]
        pairs = {f"{a}_vs_{b}": _paired(block, a, b) for a, b in g510_verify.PAIRS}
        groups[str(value)] = dict(cases=len(block), pairs=pairs)
    return groups


def review(root):
    summary = g510_verify.verify(root)
    require(summary == _read(root / "summary.json"), "Rebuilt G5.10 summary differs from the saved summary")
    spec = _read(root / "plan.json")
    sequence = trials(spec)
    cases = [_case(root, spec, sequence, case) for case in summary["cases"]]
    return dict(
        summary_verified=True,
        status=summary["status"],
        measured_trials=summary["measured_trials"],
        by_length=_groups(cases, "suffix"),
        by_owner=_groups(cases, "owner"),
        cases=cases,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--out", type=Path, help="New JSON path. Defaults to stdout.")
    args = parser.parse_args()
    if args.out is not None and args.out.exists():
        parser.error("Output already exists. Choose a new file.")
    try:
        data = json.dumps(review(args.root), indent=2, allow_nan=False)
        if args.out is None:
            print(data)
        else:
            with args.out.open("x") as output:
                print(data, file=output)
    except (OSError, ValueError, KeyError, TypeError, IndexError, OverflowError, ImportError) as exc:
        parser.exit(1, f"G5.10 review failed ({type(exc).__name__}). Check the archive, tokenizer and output file.\n")


if __name__ == "__main__":
    main()
