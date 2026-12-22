# SPDX-License-Identifier: Apache-2.0
"""Compare unpadded and padded G5.1 archives without exporting token IDs or request data."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import g51_verify
from g1_verify import TURNS, require
from g2_audit import validate_rows
from g2_verify import _read
from g5_plan import trial_dir, trials
from g51_steps import candidates, relation

# B1 is always native, including in the second deployment.
COMPARISONS = {
    "default": ("native", "split"),
    "padded": ("native_second", "split_padded"),
    "native_repeat": ("native", "native_second"),
    "pcp_repeat": ("split", "split_padded"),
    "default_vs_padded": ("native", "split_padded"),
    "second_vs_split": ("native_second", "split"),
}


def _load(root, spec):
    report = g51_verify.verify(root)
    require(report == _read(root / "summary.json"), "Rebuilt G5.1 summary disagrees with the saved summary")
    runs = {}
    for t in trials(spec):
        folder = trial_dir(root, t)
        rows = [json.loads(line) for line in (folder / "requests.jsonl").read_text().splitlines() if line.strip()]
        turns = validate_rows(rows, spec, t["mode"], suffix=t["suffix"])
        worker = _read(folder / "worker.json")
        runs[t["owner"], t["suffix"], t["mode"]] = dict(
            trial=t["index"],
            owner=t["owner"],
            suffix=t["suffix"],
            padded_run=spec["pad_projections"],
            prefix=report["trials"][t["index"]]["prefix_sha256"],
            targets={name: (turns[name]["prompt_sha256"], tuple(turns[name]["output_ids"])) for name in TURNS},
            prompts=[r["prompt_sha256"] for r in turns["bg"]],
            outputs=[tuple(r["output_ids"]) for r in turns["bg"]],
            steps=[candidates(worker, turns, i) for i in range(len(turns["bg"]))],
        )
    return report["status"], runs


def _diff(left, right):
    require(len(left) == len(right), "Different background output lengths")
    changed = [i for i, (a, b) in enumerate(zip(left, right)) if a != b]
    return dict(first=changed[0] if changed else None, last=changed[-1] if changed else None, changed=len(changed))


def _unique(options, field):
    values = {r[field] for r in options}
    return values.pop() if len(values) == 1 else None


def _context(left, right):
    """Check observable inputs only. Equal histories need not give bitwise identical decode KV."""
    shifted, reordered, history, ambiguous = [], [], [], []
    for i, (a, b) in enumerate(zip(left["steps"], right["steps"])):
        if len(a) != 1 or len(b) != 1:
            ambiguous.append(i)
        p, q = _unique(a, "position"), _unique(b, "position")
        if p is not None and q is not None:
            if p != q:
                shifted.append(i)
            n = min(p, q)
            if left["outputs"][i][:n] != right["outputs"][i][:n]:
                history.append(i)
        if len(a) == len(b) == 1 and a[0]["slot"] != b[0]["slot"]:
            reordered.append(i)
    same_prefix = left["prefix"] == right["prefix"]
    same_inputs = left["prompts"] == right["prompts"] and left["targets"]["append"][0] == right["targets"]["append"][0]
    return dict(
        same_prefix=same_prefix,
        same_prompts=same_inputs,
        shifted_positions=shifted,
        shifted_slots=reordered,
        earlier_output_changes=history,
        ambiguous_streams=ambiguous,
        aligned=bool(same_prefix and same_inputs and not (shifted or reordered or history or ambiguous)),
    )


def _controls(split, stream, natives):
    """Separate same-length native controls from supporting observations at different append lengths."""
    result = {
        name: dict(
            checked=0,
            matches=0,
            same_position=0,
            same_position_matches=0,
            same_position_and_slot=0,
            same_position_and_slot_matches=0,
            aligned_batches=0,
            aligned_matches=0,
            matching_trials=[],
        )
        for name in ("same_suffix", "other_suffix")
    }
    options = split["steps"][stream]
    pos = _unique(options, "position")
    for other in natives:
        same = other["suffix"] == split["suffix"]
        if other["prompts"][stream] != split["prompts"][stream]:
            continue
        if same and other["targets"]["append"][0] != split["targets"]["append"][0]:
            continue
        bucket = result["same_suffix" if same else "other_suffix"]
        found = split["outputs"][stream] == other["outputs"][stream]
        choices = other["steps"][stream]
        same_position = pos is not None and pos == _unique(choices, "position")
        same_row = len(options) == 1 and choices == options
        aligned = same and _context(split, other)["aligned"]
        bucket["checked"] += 1
        bucket["matches"] += int(found)
        for count, matched, condition in (
            ("same_position", "same_position_matches", same_position),
            ("same_position_and_slot", "same_position_and_slot_matches", same_row),
            ("aligned_batches", "aligned_matches", aligned),
        ):
            if condition:
                bucket[count] += 1
                bucket[matched] += int(found)
        if found:
            bucket["matching_trials"].append(
                dict(
                    padded_run=other["padded_run"],
                    trial=other["trial"],
                    owner=other["owner"],
                    suffix=other["suffix"],
                    same_position=same_position,
                    same_position_and_slot=same_row,
                )
            )
    return result


def _case(arms, stream, natives):
    split = arms["split"]
    changes = {}
    for name, (left, right) in COMPARISONS.items():
        a, b = arms[left], arms[right]
        diff = _diff(a["outputs"][stream], b["outputs"][stream])
        if diff["changed"]:
            diff["first_vs_mixed"] = {key: relation(arms[key]["steps"][stream], diff["first"]) for key in (left, right)}
        changes[name] = diff
    return dict(
        owner=split["owner"],
        suffix=split["suffix"],
        stream=stream,
        mixed={name: run["steps"][stream] for name, run in arms.items()},
        context={name: _context(arms[left], arms[right]) for name, (left, right) in COMPARISONS.items()},
        native_controls=_controls(split, stream, natives),
        **changes,
    )


def review(default_root, padded_root):
    plain, padded = [_read(root / "plan.json") for root in (default_root, padded_root)]
    for spec in (plain, padded):
        g51_verify.check_plan(spec)
    require(
        plain["pad_projections"] is False and padded["pad_projections"] is True,
        "Expected default and padded runs, in that order",
    )
    for key in ("model", "seed", "background", "bg_output", "devices", "owners", "lengths", "rules", "p_device"):
        require(plain[key] == padded[key], f"Incompatible runs: {key}")
    status_a, a = _load(default_root, plain)
    status_b, b = _load(padded_root, padded)
    natives = [run for runs in (a, b) for (_, _, mode), run in runs.items() if mode == "B1"]
    cases, target_changes, prefix_changes = [], [], []
    groups = 0
    for key in a:
        owner, suffix, mode = key
        if mode != "C":
            continue
        native = (owner, suffix, "B1")
        arms = dict(native=a[native], split=a[key], native_second=b[native], split_padded=b[key])
        require(all(run["prompts"] == a[key]["prompts"] for run in arms.values()), "Background prompts changed")
        groups += 1
        if len({r["prefix"] for r in arms.values()}) != 1:
            prefix_changes.append(dict(owner=owner, suffix=suffix))
        for turn in TURNS:
            if len({r["targets"][turn] for r in arms.values()}) != 1:
                target_changes.append(
                    dict(
                        owner=owner,
                        suffix=suffix,
                        turn=turn,
                        differing_comparisons=[
                            k
                            for k, (left, right) in COMPARISONS.items()
                            if arms[left]["targets"][turn] != arms[right]["targets"][turn]
                        ],
                    )
                )
        for stream in range(plain["background"]):
            if len({run["outputs"][stream] for run in arms.values()}) > 1:
                cases.append(_case(arms, stream, natives))
    require(groups == 16 and len(natives) == 32, "Incomplete G5.1 controls")
    return dict(
        summary_verified=True,
        default_status=status_a,
        padded_status=status_b,
        seed=plain["seed"],
        groups=groups,
        background=plain["background"],
        bg_output=plain["bg_output"],
        native_trials=len(natives),
        changed_stream_pairs={name: sum(case[name]["changed"] > 0 for case in cases) for name in COMPARISONS},
        target_changes=target_changes,
        prefix_changes=prefix_changes,
        cases=cases,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("default_root", type=Path)
    parser.add_argument("padded_root", type=Path)
    parser.add_argument("--out", type=Path, help="New JSON path. Defaults to stdout.")
    args = parser.parse_args()
    report = review(args.default_root, args.padded_root)
    data = json.dumps(report, allow_nan=False, indent=2)
    if args.out is None:
        print(data)
    else:
        with args.out.open("x") as out:
            print(data, file=out)
        print(f"Verified both summaries. {len(report['cases'])} background cases. Saved {args.out}")


if __name__ == "__main__":
    main()
