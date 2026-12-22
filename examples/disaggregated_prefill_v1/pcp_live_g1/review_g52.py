# SPDX-License-Identifier: Apache-2.0
"""Compare G5.2 output trajectories across modes and deployments without exporting token IDs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import g5_verify
import g52_verify
from g1_verify import TURNS, require
from g2_verify import _read
from g5_plan import trial_dir, trials
from g51_steps import candidates, relation
from g52_plan import seed_for
from review_g51 import _context, _diff


def trajectory(trial, record, turns, worker, seed):
    """Extract the per-stream observations common to G5.2 and G5.3."""
    return dict(
        trial=trial["index"],
        seed=seed,
        prefix=record["prefix_sha256"],
        targets={name: (turns[name]["prompt_sha256"], tuple(turns[name]["output_ids"])) for name in TURNS},
        prompts=[row["prompt_sha256"] for row in turns["bg"]],
        outputs=[tuple(row["output_ids"]) for row in turns["bg"]],
        steps=[candidates(worker, turns, i) for i in range(len(turns["bg"]))],
        received=[sum(n for t, n in row["chunks"] if t < turns["append"]["send_ns"]) for row in turns["bg"]],
        decode_inputs=(worker["decode_lengths"], worker["decode_ids"]),
        decode_top1=worker["top1"][:-1],
        reuse_hit=record["reuse_hit"],
        kv_checked=record["kv_checked"],
    )


def _load(root, spec):
    report = g52_verify.verify(root)
    require(report == _read(root / "summary.json"), "Rebuilt G5.2 summary disagrees with the saved summary")
    records = {}
    for trial in trials(spec):
        record, turns = g5_verify.verify_trial(root, spec, trial)
        worker = _read(trial_dir(root, trial) / "worker.json")
        records[trial["owner"], trial["suffix"], trial["mode"]] = trajectory(
            trial, record, turns, worker, seed_for(spec, trial)
        )
    return report["status"], records


def _compare(owner, suffix, left, right):
    require(left["seed"] == right["seed"] and left["prompts"] == right["prompts"], "Different background inputs")
    targets, background = {}, []
    for name in TURNS:
        (a, x), (b, y) = left["targets"][name], right["targets"][name]
        targets[name] = dict(same_prompt=a == b, length=len(x), **_diff(x, y))
    for i, (x, y) in enumerate(zip(left["outputs"], right["outputs"])):
        if x == y:
            continue
        diff = _diff(x, y)
        mixed = dict(left=left["steps"][i], right=right["steps"][i])
        order = {key: relation(options, diff["first"]) for key, options in mixed.items()}
        received = [left["received"][i], right["received"][i]]
        background.append(
            dict(
                stream=i,
                mixed=mixed,
                first_vs_mixed=order,
                received_before_append=received,
                first_received_before_both_appends=diff["first"] < min(received),
                **diff,
            )
        )
    return dict(
        owner=owner,
        suffix=suffix,
        trials=[left["trial"], right["trial"]],
        same_warm_prefix=left["prefix"] == right["prefix"],
        same_ordered_decode_inputs=left["decode_inputs"] == right["decode_inputs"],
        same_ordered_decode_top1=left["decode_top1"] == right["decode_top1"],
        reuse_hits=[left["reuse_hit"], right["reuse_hit"]],
        kv_checked=[left["kv_checked"], right["kv_checked"]],
        context=_context(left, right),
        targets=targets,
        background=background,
    )


def _summary(status, records):
    pairs = [
        _compare(owner, suffix, native, records[owner, suffix, "C"])
        for (owner, suffix, mode), native in records.items()
        if mode == "B1"
    ]
    counts = {"before": 0, "at": 0, "after": 0, "uncertain": 0}
    for pair in pairs:
        for case in pair["background"]:
            order = case["first_vs_mixed"]
            known = order["left"] == order["right"] and order["left"] != "ambiguous"
            counts[order["left"] if known else "uncertain"] += 1
    changed = {turn: sum(p["targets"][turn]["changed"] > 0 for p in pairs) for turn in TURNS}
    return dict(
        status=status,
        prefix_changes=sum(not p["same_warm_prefix"] for p in pairs),
        changed_target_pairs=changed,
        background_first_vs_mixed=counts,
        pairs=pairs,
    )


def _prefix_groups(records):
    """Label equal digests locally to one owner. Never disclose the input or its digest."""
    owners = {}
    for label, runs in records.items():
        for (owner, suffix, mode), run in runs.items():
            variants = owners.setdefault(owner, {})
            key = (run["targets"]["prime"][0], run["prefix"])
            variants.setdefault(key, []).append(dict(run=label, suffix=suffix, mode=mode, trial=run["trial"]))
    return [dict(owner=owner, groups=list(variants.values())) for owner, variants in owners.items()]


def review(eight_root, four_root):
    eight, four = [_read(path / "plan.json") for path in (eight_root, four_root)]
    require(len(eight["devices"]) == 8 and len(four["devices"]) == 4, "Expected 8D then 4D archives")
    require(eight["devices"][:4] == four["devices"], "The first four decoders must be the same and in order")
    for key in ("model", "seed", "p_device", "background", "bg_output", "rules"):
        require(eight[key] == four[key], f"Incompatible G5.2 plans: {key}")
    status8, runs8 = _load(eight_root, eight)
    status4, runs4 = _load(four_root, four)
    cross = []
    for owner in four["owners"]:
        item = dict(owner=owner, suffix=2048)
        for mode, name in (("B1", "native"), ("C", "split")):
            key = owner, 2048, mode
            item[name] = _compare(owner, 2048, runs8[key], runs4[key])
        cross.append(item)
    return dict(
        summary_verified=True,
        background=eight["background"],
        bg_output=eight["bg_output"],
        runs={"8d": _summary(status8, runs8), "4d": _summary(status4, runs4)},
        cross_size=cross,
        prefix_groups=_prefix_groups({"8d": runs8, "4d": runs4}),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("eight_root", type=Path)
    parser.add_argument("four_root", type=Path)
    parser.add_argument("--out", type=Path, help="New JSON path. Defaults to stdout.")
    args = parser.parse_args()
    report = review(args.eight_root, args.four_root)
    data = json.dumps(report, allow_nan=False, indent=2)
    if args.out is None:
        print(data)
    else:
        with args.out.open("x") as out:
            print(data, file=out)
        print(f"Verified 8D and 4D summaries. Saved {args.out}")


if __name__ == "__main__":
    main()
