# SPDX-License-Identifier: Apache-2.0
"""Review a G5.36 summary without a tokenizer, NPU, or the original request logs."""

import argparse
import csv
import json
from collections import Counter, defaultdict
from math import isclose
from pathlib import Path
from statistics import mean, stdev

import g536_stats
import review_g535
from g1_verify import require
from g534_stats import ARMS, REPEATS, SLOTS, TPOT
from g536_verify import validate_receipt


def _execution(report, mode):
    dep = report["deployments"][mode]
    spec = dict(g536_mode=mode, g535_smoke=report["smoke"])
    rows = report["execution"][mode]
    require(len(rows) == dep["trials"] and dep["groups_closed"] == 1, "Incomplete deployment")
    counts = Counter(steps=0, replays=0, reuse_hits=0, audits=0)
    for section in ("warmup", "cases", "drain"):
        for case in dep[section]:
            for slot, arm in case["arms"].items():
                index = arm["index"]
                row = validate_receipt(rows[index], spec, dict(case, index=index), f"{mode}/{index}")
                for phase in ("before", "after"):
                    for value in row[phase].values():
                        counts.update(steps=value["steps"], replays=value["replays"])
                require(row["after"][str(case["background"] + 1)]["steps"] == 31, "Incomplete append decode")
                readback = arm["readback"]
                require(readback["reuse_hit"] == 12288, "Incomplete KV reuse")
                counts["reuse_hits"] += 1
                if section == "cases" and slot == "audit":
                    require(
                        readback["kv_checked"] is True
                        and readback["checked_tensors"] == 96
                        and ("memory" not in report or readback["reference_storage"] == "cpu"),
                        "Incomplete KV audit",
                    )
                    counts["audits"] += 1
    require(counts["audits"] == dep["audit_trials"], "Wrong audit count")
    return dict(counts)


def _pairs(dep, block, load):
    # Keep the same seeds across owners, repeats, both deployments and the warm control.
    selected = [case for case in dep["cases"] if case["background"] == load]
    missing = {case["seed"] for case in selected if any("excluded" in case["arms"][slot]["windows"] for slot in SLOTS)}
    return selected, missing.intersection(block["matched_seeds"])


def _row(case, mode, repeat):
    data = review_g535._breakdown(case, repeat)
    row = dict(mode=mode, background=case["background"], owner=case["owner"], seed=case["seed"], repeat=repeat)
    for label, role in ARMS.items():
        t = case["arms"][f"{role}{repeat}"]["timing"]
        row.update({f"{role}_{key}_ms": val for key, val in data[label].items()})
        row[f"{role}_session_ms"] = t["session_ms"]
        row[f"{role}_warm_plus_ttft_ms"] = t["warm_plus_ttft_ms"]
    for name in ("tpot", "peak_share", "other_share", "ttft", "session"):
        row[f"delta_{name}_ms"] = row[f"pcp_{name}_ms"] - row[f"native_{name}_ms"]
    require(
        isclose(row["delta_tpot_ms"], row["delta_peak_share_ms"] + row["delta_other_share_ms"], abs_tol=1e-8),
        "PCP and native TPOT differences do not agree with window sums",
    )
    return row


def _stats(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row["seed"]].append(row["delta_tpot_ms"])
    deltas = {str(k): mean(v) for k, v in sorted(groups.items())}
    return dict(
        pairs=len(rows),
        faster_pairs=sum(r["delta_tpot_ms"] < 0 for r in rows),
        seed_delta_ms=deltas,
        seed_delta_stdev_ms=stdev(deltas.values()) if len(deltas) > 1 else None,
        mean_ms={k: mean(r[k] for r in rows) for k in rows[0] if k.endswith("_ms")} if rows else {},
    )


def review(report):
    smoke = report["smoke"]
    require(
        type(smoke) is bool and report["status"] == ("G536_SMOKE_REVIEW" if smoke else "G536_REVIEW"),
        "Expected a G5.36 summary",
    )
    deps = report["deployments"]
    require(set(deps) == {"eager", "graph"} and report["trials"] == (24 if smoke else 370), "Wrong G5.36 trial set")
    checked = {}
    for name, dep in deps.items():
        require(dep["smoke"] is smoke, "Mixed smoke and full results")
        review_g535.review(dep)
        checked[name] = _execution(report, name)

    comparison = g536_stats.summarize(deps["eager"], deps["graph"])
    require(comparison == report["comparison"], "G5.36 comparisons disagree with the per-trial records")
    result, pairs = {}, []
    for load, block in comparison["by_background"].items():
        inputs = {mode: _pairs(dep, block, int(load)) for mode, dep in deps.items()}
        missing = set.union(*(absent for _, absent in inputs.values()))
        seeds = set(block["matched_seeds"]) - missing
        entry = dict(
            excluded_seeds=block["excluded_seeds"],
            missing_windows=sorted(missing),
            paired_scores=block["paired_scores"],
            tpot=block["timing"][TPOT],
        )
        for mode, (cases, _) in inputs.items():
            rows = [_row(case, mode, i) for case in cases if case["seed"] in seeds for i in REPEATS]
            entry[mode] = _stats(rows)
            pairs.extend(rows)
        result[load] = entry
    return dict(source_status=report["status"], execution=checked, by_background=result), pairs


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("summary", type=Path)
    parser.add_argument("--csv", type=Path, help="Write matched rows with complete timing windows to a new CSV file")
    args = parser.parse_args(argv)
    result, rows = review(json.loads(args.summary.read_bytes()))
    if args.csv:
        require(rows, "No matched rows with complete windows")
        with args.csv.open("x", newline="", encoding="utf-8") as out:
            writer = csv.DictWriter(out, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
