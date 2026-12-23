# SPDX-License-Identifier: Apache-2.0
"""Recheck G5.9 timing, answer leakage and the mixed positions of changed background streams."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import g5_verify
import g59_verify
from g1_verify import require
from g2_metrics import _stream
from g2_verify import _read
from g5_plan import trial_dir, trials
from g51_steps import candidates, relation
from g59_plan import ARMS


def _timing(row, worker, turns):
    # Exchange is already inside mixed_ms. The residuals compare durations from different
    # observation windows, so a near-zero difference alone cannot prove a causal link.
    result = dict(row["timing"])
    mixed, teardown = result["mixed_ms"], worker["teardown_ms"]
    gap = result["bg_append_max_gap_ms"]
    result.update(
        teardown_ms=teardown,
        exchange_ms=worker["exchange_ms"],
        reuse_ttft_ms=_stream(turns["reuse"])[0]["ttft_ms"],
        ttft_minus_mixed_ms=result["append_ttft_ms"] - mixed,
        ttft_minus_mixed_teardown_ms=result["append_ttft_ms"] - mixed - teardown,
        gap_minus_mixed_teardown_ms=None if gap is None else gap - mixed - teardown,
    )
    return result


def _change(left, right, diff):
    stream, position = diff["index"], diff["position"]
    a, b = (candidates(worker, turns, stream) for worker, turns in (left, right))
    return dict(
        stream=stream,
        first=position,
        left_positions=sorted({candidate["position"] for candidate in a}),
        right_positions=sorted({candidate["position"] for candidate in b}),
        left=relation(a, position),
        right=relation(b, position),
        relation=relation(a + b, position),
    )


def _case(root, spec, sequence, case):
    timing, samples = {}, {}
    for arm, row in case["arms"].items():
        trial = sequence[row["index"]]
        require(not trial["warmup"] and trial["arm"] == arm, "Unexpected G5.9 trial")
        _, turns = g5_verify.verify_trial(root, spec, trial)
        worker = _read(trial_dir(root, trial) / "worker.json")
        timing[arm] = _timing(row, worker, turns)
        samples[arm] = worker, turns

    exclusions, changes = {}, {}
    for key, pair in case["comparisons"].items():
        a, b = key.split("_vs_")
        if not pair["eligible"]["reuse"]:
            exclusions[key] = dict(
                leaked_by=[arm for arm in (a, b) if case["arms"][arm]["reuse_leaked"]],
                input_changed=not pair["same_inputs"]["reuse"],
            )
        diffs = [_change(samples[a], samples[b], diff) for diff in pair["first_changes"] if diff["turn"] == "bg"]
        if diffs:
            changes[key] = diffs
    return dict(
        owner=case["owner"],
        suffix=case["suffix"],
        iteration=case["iteration"],
        timing=timing,
        same_inputs={k: pair["same_inputs"] for k, pair in case["comparisons"].items()},
        reuse_exclusions=exclusions,
        background_changes=changes,
    )


def _paired(cases, name, arm):
    result = {}
    for metric in cases[0]["timing"]["native"]:
        # Answer leakage rules apply to scoring only. Keep same-input times for either turn.
        turn = "reuse" if metric == "reuse_ttft_ms" else "append"
        values = []
        for case in cases:
            if not case["same_inputs"][name][turn]:
                continue
            left, right = (case["timing"][key][metric] for key in ("native", arm))
            if left is not None and right is not None:
                values.append((left, right))
        result[metric] = g59_verify._timing(values)
    return result


def review(root):
    summary = g59_verify.verify(root)
    require(summary == _read(root / "summary.json"), "Rebuilt G5.9 summary differs from the saved summary")
    spec = _read(root / "plan.json")
    sequence = trials(spec)
    cases = [_case(root, spec, sequence, case) for case in summary["cases"]]
    by_length = {}
    for suffix in spec["lengths"]:
        block = [case for case in cases if case["suffix"] == suffix]
        by_length[str(suffix)] = {
            f"native_vs_{arm}": _paired(block, f"native_vs_{arm}", arm) for arm in ARMS if arm != "native"
        }
    return dict(
        summary_verified=True,
        status=summary["status"],
        measured_trials=summary["measured_trials"],
        by_length=by_length,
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
        parser.exit(1, f"G5.9 review failed ({type(exc).__name__}). Check the archive, tokenizer and output file.\n")


if __name__ == "__main__":
    main()
