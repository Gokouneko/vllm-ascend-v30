# SPDX-License-Identifier: Apache-2.0
"""Repeat G5.27 in reverse order and pair both runs by owner, seed and repetition."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from statistics import mean, median

import g5_verify
import g526_verify
import g529_phases
import review_g528
from g1_verify import digest, require
from g2_verify import _read
from g5_plan import trial_dir
from g518_results import result_files
from g526_plan import step_folders

FORWARD = ["single", "chunked"]
REVERSE = ["chunked", "single"]
CONFIG = ("model", "devices", "p_device", "seed", "bg_output", "background", "rules", "linear_backend")
TIMING = (
    "bg_append_max_gap_ms",
    "append_ttft_ms",
    "prefix_budget_ms",
    "bg_tpot_mean_ms",
    "bg_pre16_ms",
    "full_adjusted_tpot_ms",
    "mixed_ms",
    "exchange_ms",
    "bg_post_mean_ms",
)


def _plan(root, order):
    specs, jobs = g526_verify._plans(root)
    spec = specs["single"]
    require(spec.get("g527") and spec["deployment_order"] == order, f"Expected G5.27 order {order}")
    require(not (root / "failure.json").exists(), "Failed deployment")
    return specs, jobs


def _arm(root, spec, trial, arm, gap):
    folder = trial_dir(root, trial)
    _, _, turns = g5_verify.read_client(folder, spec, trial)
    workers = [_read(d / "worker.json") for d in step_folders(folder, trial)]
    values = {k: arm["timing"][k] for k in TIMING}
    values.update(g529_phases.measure(turns, workers, arm, gap))
    # Compare the actual inputs locally. Do not export prompt IDs or hashes.
    prompts = tuple(digest(t["prompt_ids"]) for t in (turns["prime"], turns["append"], *turns["bg"]))
    return values, prompts


def _delta(left, right, gap):
    values = {k: right[k] - v if v is not None and right[k] is not None else None for k, v in left.items()}
    for name, weight in (("own_ms", 0), ("common_mean_ms", 1.5), ("common_single_ms", 2)):
        values[name] = (gap["low_ms"] + weight * gap["baseline_delta_ms"]) if gap and gap["exact"] else None
    return values


def _round(root, plan):
    specs, jobs = plan
    gaps = review_g528.review(root)  # Includes full G5.27 reconstruction and validation.
    source = _read(root / "summary.json")
    cases = [source["deployments"][name]["cases"] for name in FORWARD]
    rows = {}
    for single, chunked, aligned in zip(*cases, gaps["methods"]["early"]["cases"]):
        key = aligned["owner"], aligned["seed"]
        require(
            key not in rows and all((c["owner"], c["seed"]) == key for c in (single, chunked)),
            "Mismatched owner or seed",
        )
        rows[key] = []
        for repeat, pair in enumerate(aligned["repeats"], 1):
            values, inputs = [], []
            for name, case in zip(FORWARD, (single, chunked)):
                arm = case["arms"][f"early{repeat}"]
                item = jobs[name][arm["index"]]
                metrics, prompts = _arm(root / name, specs[name], item, arm, pair[name])
                values.append(metrics)
                inputs.append(prompts)
            require(inputs[0] == inputs[1], "Mismatched single and chunked prompts")
            rows[key].append((_delta(*values, pair["delta"]), inputs[0]))
    require(len(rows) == 12 and all(len(row) == 2 for row in rows.values()), "Incomplete G5.29 input set")
    return source, gaps, rows


def _stats(rows):
    results = {}
    for k in rows[0]["forward"][0]:
        # Both repeats in both orders must be present. A missing value removes only that metric.
        cells = [[rep[k] for order in ("forward", "reverse") for rep in row[order]] for row in rows]
        cells = [v for v in cells if None not in v]
        first = [mean(v[:2]) for v in cells]
        second = [mean(v[2:]) for v in cells]
        combined = [mean(v) for v in cells]
        results[k] = dict(
            n=len(cells),
            forward=median(first) if cells else None,
            reverse=median(second) if cells else None,
            median_delta=median(combined) if cells else None,
            mean_delta=mean(combined) if cells else None,
            faster=sum(v < 0 for v in combined),
            faster_both_orders=sum(a < 0 and b < 0 for a, b in zip(first, second)),
            faster_all_four=sum(max(v) < 0 for v in cells),
        )
    return results


def _pair(first, second):
    require(first.keys() == second.keys(), "Mismatched owner and seed sets")
    cases = []
    for (owner, seed), a in first.items():
        b = second[owner, seed]
        require([r[1] for r in a] == [r[1] for r in b], "Input tokens changed between deployment orders")
        cases.append(dict(owner=owner, seed=seed, forward=[r[0] for r in a], reverse=[r[0] for r in b]))
    owners = sorted({r["owner"] for r in cases})
    return dict(
        overall=_stats(cases),
        by_owner={str(o): _stats([r for r in cases if r["owner"] == o]) for o in owners},
        cases=cases,
    )


def _compare(first, second):
    previous, old_gaps, a = first
    current, gaps, b = second
    states = {rec["status"] for rec in (previous, current)}
    early = _pair(a, b)
    complete = all(v["n"] == 12 for v in early["overall"].values())
    status = (
        "REVIEW" if "G527_REVIEW" in states or not complete else ("PASS" if states == {"G527_PASS"} else "CANDIDATE")
    )
    return dict(
        status=f"G529_{status}",
        delta="chunked_minus_single",
        forward_sha256=old_gaps["source_sha256"],
        forward_status=previous["status"],
        reverse_g527=current,
        reverse_g528=gaps,
        early=early,
    )


def _launch(spec, out, dry_run):
    import launch_g5

    argv = [
        "--g527",
        "--chunks",
        "2",
        "--out",
        str(out),
        "--model",
        spec["model"],
        "--seed",
        str(spec["seed"]),
        "--p-device",
        str(spec["p_device"]),
        "--devices",
        ",".join(map(str, spec["devices"])),
    ]
    for field in ("port", "kv_port", "link_port"):
        argv.extend(["--" + field.replace("_", "-"), str(spec[field])])
    if os.environ.get("EXP"):
        argv.extend(["--exp-dir", os.environ["EXP"]])
    if dry_run:
        argv.append("--dry-run")
    rc = launch_g5.main(argv)
    if dry_run:
        require(rc == 0, "G5.29 dry run failed")
        return
    status = _read(out / "summary.json")["status"]
    require(
        (rc == 0 and status == "G527_PASS") or (rc == 1 and status in ("G527_CANDIDATE", "G527_REVIEW")),
        "Reverse deployment did not complete",
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--first", type=Path, default=Path("/workspace/m0/pcp-results/g527-run1"))
    parser.add_argument("--out", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--review-only", action="store_true", help="Use existing reverse logs without launching services")
    args = parser.parse_args(argv)
    first, out = args.first.resolve(), args.out.resolve()
    require(first != out and first not in out.parents and out not in first.parents, "Use separate result directories")
    original = _plan(first, FORWARD)
    spec = original[0]["single"]
    if not args.review_only:
        require(not out.exists(), "Use a new OUT or --review-only")
    if args.dry_run:
        _launch(spec, out, True)
        return
    print("G529 verifying first deployment order on CPU", flush=True)
    prior = _round(first, original)
    if not args.review_only:
        _launch(spec, out, False)
    reverse = _plan(out, REVERSE)
    require(
        all(spec[k] == reverse[0]["single"][k] for k in CONFIG) and original[1] == reverse[1],
        "Configuration or trials changed between deployment orders",
    )
    report = _compare(prior, _round(out, reverse))
    folder = out / "g529"
    folder.mkdir(exist_ok=True)
    review_g528._save(
        folder / "summary.json", (json.dumps(report, separators=(",", ":"), allow_nan=False) + "\n").encode()
    )
    files = result_files(folder, stage="g529")
    print(report["status"], "early", flush=True)
    for k in ("own_ms", "common_mean_ms", "bg_tpot_mean_ms", "full_adjusted_tpot_ms", "append_ttft_ms"):
        print(k, report["early"]["overall"][k])
    print("G529 upload files", *files, sep="\n")


if __name__ == "__main__":
    main()
