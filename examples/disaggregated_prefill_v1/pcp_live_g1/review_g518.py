# SPDX-License-Identifier: Apache-2.0
"""G5.19 offline review of G5.18 target changes and background decode timing."""

from __future__ import annotations

import argparse
import json
from itertools import combinations
from pathlib import Path

import g5_verify
import g59_inputs
import g518_verify
import g519_tokens
import g519_window
from g1_verify import require
from g2_verify import _read
from g5_plan import trial_dir, trials
from g513_verify import _timing
from g518_plan import AUDITS, METHODS


def _case(root, spec, sequence, case, tokenizer):
    turns, arms, changes = {}, {}, {}
    task = g59_inputs.build(spec["model"], case["seed"], case["suffix"])
    for slot, arm in case["arms"].items():
        trial = sequence[arm["index"]]
        require(trial["slot"] == slot and trial["seed"] == case["seed"], "Wrong G5.18 input")
        _, turns[slot] = g5_verify.verify_trial(root, spec, trial)
        if slot not in AUDITS:
            worker = _read(trial_dir(root, trial) / "worker.json")
            arms[slot] = g519_window.aligned(worker, turns[slot], arm["timing"])
    for key, comparison in case["comparisons"].items():
        a, b = key.split("_vs_")
        rows = g519_tokens.compare(turns[a], turns[b], comparison, tokenizer, task["answers"])["changes"]
        if rows:
            changes[key] = rows
    return dict(
        owner=case["owner"],
        suffix=case["suffix"],
        iteration=case["iteration"],
        order=case["order"],
        arms=arms,
        changes=changes,
    )


def _targets(block, a, b, turn):
    """Count distinct inputs, never double-counting repeated paths or downstream prompt changes."""
    comparable = eligible = changed = visible = incomplete = 0
    for case in block:
        keys = (f"{a}1_vs_{b}1", f"{a}2_vs_{b}2", f"{a}1_vs_{a}2", f"{b}1_vs_{b}2")
        if not all(case["comparisons"][key]["same_inputs"][turn] for key in keys):
            continue
        comparable += 1
        eligible += int(all(case["comparisons"][key]["eligible"][turn] for key in keys))
        diffs = [x for k in keys[:2] for x in case["changes"].get(k, []) if x["turn"] == turn]
        changed += int(bool(diffs))
        visible += int(any(not x["visible_equal"] for x in diffs))
        incomplete += int(any(not x["answer_complete"] for x in diffs))
    return dict(
        inputs=len(block),
        comparable=comparable,
        eligible=eligible,
        changed=changed,
        visible_changed=visible,
        without_common_six_digits=incomplete,
    )


def _block(block):
    result = {}
    for a, b in combinations(METHODS, 2):
        result[f"{a}_vs_{b}"] = dict(
            targets={turn: _targets(block, a, b, turn) for turn in ("append", "reuse")},
            timing={metric: _timing(block, metric, a, b) for metric in g519_window.METRICS},
        )
    return result


def review(root):
    source = _read(root / "summary.json")
    require(source.get("status") in {"G518_REVIEW", "G518_CANDIDATE", "G518_PASS"}, "Need a complete G5.18 run")
    require(g518_verify.verify(root) == source, "Rebuilt G5.18 summary differs from the saved summary")
    spec = _read(root / "plan.json")
    sequence = trials(spec)
    tokenizer = g59_inputs._tokenizer(spec["model"])
    cases = [_case(root, spec, sequence, c, tokenizer) for c in source["cases"]]
    # Reuse G5.18's paired input checks. Keep the original comparisons private to this step.
    paired = [dict(**case, comparisons=old["comparisons"]) for case, old in zip(cases, source["cases"])]
    coverage = [arm["coverage"] for case in cases for arm in case["arms"].values()]
    return dict(
        status="G519_COMPLETE",
        source_status=source["status"],
        summary_verified=True,
        trials=len(sequence),
        timing_trials=len(coverage),
        aligned_trials=sum(not row["missing"] for row in coverage),
        streams=sum(row["streams"] for row in coverage),
        aligned_streams=sum(row["aligned"] for row in coverage),
        peak_matches=sum(row["peak_matches"] for row in coverage),
        by_length={str(n): _block([c for c in paired if c["suffix"] == n]) for n in spec["lengths"]},
        cases=cases,
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="Complete G5.18 directory including all trial logs")
    parser.add_argument("--out", type=Path, required=True, help="New aggregate JSON, without token IDs or text")
    args = parser.parse_args(argv)
    if args.out.exists():
        parser.error("Output already exists. Choose another path.")
    try:
        report = review(args.root)
        text = json.dumps(report, separators=(",", ":"), allow_nan=False)
        with args.out.open("x", encoding="utf-8") as output:
            output.write(text + "\n")
    except (OSError, ValueError, KeyError, IndexError, TypeError, ImportError) as exc:
        parser.error(str(exc))
    print(report["status"], report["source_status"], args.out)
    print(f"Aligned trials: {report['aligned_trials']}/{report['timing_trials']}")


if __name__ == "__main__":
    main()
