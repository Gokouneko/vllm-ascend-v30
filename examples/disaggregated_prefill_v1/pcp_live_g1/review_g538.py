# SPDX-License-Identifier: Apache-2.0
"""Audit G5.38 receipts, output divergence and one-time KV costs from a transferred summary."""

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

import g538_stats
from g1_verify import require
from g533_windows import WIDTHS
from g536_verify import validate_receipt

GAPS = sum(WIDTHS.values())  # 128 background tokens, first to last.


def _execution(report):
    rows = report["execution"]
    counts = Counter()
    seen = set()
    spec = dict(
        g536_mode="graph",
        g538_sweep=True,
        g535_smoke=report["smoke"],
        g538_four_streams=report.get("g538_four_streams", False),
    )
    for stage in ("warmup", "cases", "drain"):
        for case in report[stage]:
            length, load = case["suffix"], case["background"]
            for slot, arm in case["arms"].items():
                index = arm["index"]
                require(0 <= index < len(rows) and index not in seen, "Missing or duplicate G5.38 receipt")
                seen.add(index)
                row = validate_receipt(rows[index], spec, dict(case, index=index), str(index))
                require(row["after"][str(load + 1)]["steps"] == 31, "Wrong G5.38 append decode count")
                counts["decode_replays"] += sum(
                    v["replays"] for phase in ("before", "after") for v in row[phase].values()
                )
                audit = slot in ("audit", "drain")
                check = arm["readback"]
                require(
                    arm["width"] == (1 if slot.startswith("native") else 4)
                    and check["reuse_hit"] == 8192 + length
                    and check["kv_checked"] is audit
                    and check["checked_tensors"] == (96 if audit else 0),
                    "Wrong G5.38 width, KV hit or independent audit",
                )
                if stage == "cases" and audit:
                    counts["audit_tensors"] += check["checked_tensors"]
    require(
        len(seen) == len(rows) == report["trials"]
        and report["groups_closed"] == 1
        and counts["audit_tensors"] == 96 * report["audit_trials"],
        "Incomplete G5.38 deployment",
    )
    return counts


def _pair(case, repeat):
    native, pcp = (case["arms"][f"{arm}{repeat}"] for arm in ("native", "pcp"))
    key = f"native{repeat}_vs_pcp{repeat}"
    comp = case["comparisons"][key]
    same = comp["same_inputs"]["reuse"]
    leaked = native["reuse_leaked"] or pcp["reuse_leaked"]
    require(comp["eligible"]["reuse"] == (same and not leaked), "Inconsistent G5.38 reuse eligibility")
    change = next((c for c in comp["first_changes"] if c["turn"] == "append"), None)
    details = case["output_details"].get(key, {}).get("changes", [])
    answer = next((c for c in details if c["turn"] == "append"), None)
    x, y = native["timing"], pcp["timing"]
    gain = x["bg_tpot_mean_ms"] - y["bg_tpot_mean_ms"]
    extra = y["warm_ms"] - x["warm_ms"]
    return dict(
        background=case["background"],
        suffix=case["suffix"],
        owner=case["owner"],
        seed=case["seed"],
        repeat=repeat,
        native_tpot_ms=x["bg_tpot_mean_ms"],
        pcp_tpot_ms=y["bg_tpot_mean_ms"],
        saved_ms_per_token=gain,
        native_peak_ms=x["bg_peak_mean_ms"],
        pcp_peak_ms=y["bg_peak_mean_ms"],
        native_ttft_ms=x["append_ttft_ms"],
        pcp_ttft_ms=y["append_ttft_ms"],
        extra_warm_ms=extra,
        span_saved_after_warm_ms=gain * GAPS - extra,
        ttft_saved_after_warm_ms=x["append_ttft_ms"] - y["append_ttft_ms"] - extra,
        first_changed_append_token=change["position"] + 1 if change else None,
        answer_complete_before_change=answer["answer_complete"] if answer else None,
        reuse_input_changed=not same,
        reuse_answer_in_append=leaked,
        reuse_eligible=comp["eligible"]["reuse"],
    )


def review(report):
    g538_stats.review(report)
    counts = _execution(report)
    groups = defaultdict(list)
    pairs = []
    for case in report["cases"]:
        load, length = case["background"], case["suffix"]
        if case["seed"] not in report["by_background"][str(load)]["matched_seeds"]:
            continue
        for repeat in (1, 2):
            pair = _pair(case, repeat)
            pairs.append(pair)
            groups[load, length].append(pair)
            counts["append_changed"] += pair["first_changed_append_token"] is not None
            counts["changed_after_answer"] += pair["answer_complete_before_change"] is True
            counts["reuse_eligible"] += pair["reuse_eligible"]
            counts["reuse_input_changed"] += pair["reuse_input_changed"]
            counts["reuse_answer_in_append"] += pair["reuse_answer_in_append"]
            counts["reuse_both_reasons"] += pair["reuse_input_changed"] and pair["reuse_answer_in_append"]
    cells = []
    for (load, length), rows in sorted(groups.items()):
        net = [r["span_saved_after_warm_ms"] for r in rows]
        cells.append(
            dict(
                background=load,
                suffix=length,
                pairs=len(rows),
                faster_pairs=sum(r["saved_ms_per_token"] > 0 for r in rows),
                mean_span_saved_after_warm_ms=mean(net),
                span_faster_after_warm=sum(t > 0 for t in net),
                mean_ttft_saved_after_warm_ms=mean(r["ttft_saved_after_warm_ms"] for r in rows),
                ttft_faster_after_warm=sum(r["ttft_saved_after_warm_ms"] > 0 for r in rows),
            )
        )
    return dict(counts=counts, matched_pairs=len(pairs), cells=cells), pairs


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("summary", type=Path)
    parser.add_argument("--csv", type=Path, help="New file for matched pairs, one-based token positions")
    args = parser.parse_args()
    result, rows = review(json.loads(args.summary.read_bytes()))
    if args.csv:
        require(rows, "No matched timing pairs")
        with args.csv.open("x", newline="") as out:
            writer = csv.DictWriter(out, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    print(json.dumps(result, allow_nan=False, indent=2))
