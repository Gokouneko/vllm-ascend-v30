# SPDX-License-Identifier: Apache-2.0
"""Recompute G5.37 pairs and one-time prefix sensitivity from an experiment summary."""

import argparse
import csv
import json
from collections import Counter, defaultdict
from itertools import product
from math import isclose
from pathlib import Path
from statistics import mean

import g537_stats
from g1_verify import require
from g5_sweeps import CONTROL_SEED
from g536_verify import validate_receipt
from g537_plan import APPEND_OUTPUT, BG_INPUT, BG_OUTPUT, COUNTS, LOADS, milestones


def _check(summary):
    smoke = summary["smoke"]
    rows = summary["rows"]
    owners = summary["memory"]["owners"]
    require(
        type(smoke) is bool
        and summary["status"] == ("G537_SMOKE_REVIEW" if smoke else "G537_REVIEW")
        and summary["groups_closed"] == 1
        and summary["trials"] == len(rows) == (14 if smoke else 413)
        and summary["total_appends"] == sum(r["injections"] for r in rows) == (49 if smoke else 1513)
        and (summary["background_input"], summary["background_output"], summary["append_output"])
        == (BG_INPUT, BG_OUTPUT, APPEND_OUTPUT)
        and len(set(owners)) == (1 if smoke else 2),
        "Incomplete G5.37 summary or wrong observation window",
    )
    graph = dict(g536_mode="graph", g535_smoke=smoke)
    cells, counts = defaultdict(dict), Counter()
    for index, r in enumerate(rows):
        k, load, slot = r["injections"], r["background"], r["slot"]
        audit = slot in ("audit", "drain")
        require(
            index == r["index"]
            and (slot in g537_stats.SLOTS or audit)
            and r["mode"] == ("B1" if slot.startswith("native") else "C")
            and r["checked_tensors"] == [96 if audit else 0] * k,
            "Wrong G5.37 trial or KV coverage",
        )
        receipt = validate_receipt(r["graph"], graph, dict(r, suffix=4096), str(index))
        require(receipt["after"][str(load + 1)]["replays"] == k * (APPEND_OUTPUT - 1), "Wrong decode count")
        counts["replays"] += sum(v["replays"] for phase in ("before", "after") for v in receipt[phase].values())
        t = r["timing"]
        events = t["events"]
        require(
            tuple(e["target"] for e in events) == milestones(k)
            and all(
                e["index"] == i and e["target"] <= e["min_before"] <= e["max_before"] < BG_OUTPUT
                for i, e in enumerate(events)
            )
            and len(r["mixed_by_event_ms"]) == k
            and isclose(mean(r["mixed_by_event_ms"]), t["mixed_ms"])
            and isclose(mean(e["ttft_ms"] for e in events), t["ttft_ms"])
            and (t["peak_ms"] is None or isclose(mean(e["peak_ms"] for e in events), t["peak_ms"])),
            "Wrong G5.37 event timing",
        )
        if r["warmup"] or audit:
            counts["warmup" if r["warmup"] else slot] += 1
            if slot == "audit" and not r["warmup"]:
                counts["audited_appends"] += k
            continue
        cells[load, k, r["seed"], r["owner"]][slot] = r
    seeds = [CONTROL_SEED + 9 * i for i in range(1, 2 if smoke else 7)]
    expected = product(LOADS[:1] if smoke else LOADS, (1, 8) if smoke else COUNTS, seeds, owners)
    require(
        set(cells) == set(expected)
        and (counts["warmup"], counts["audit"], counts["drain"]) == ((3, 2, 1) if smoke else (12, 16, 1))
        and g537_stats.summarize(rows) == summary["comparison"],
        "Incomplete grid or mismatched G5.37 aggregate",
    )
    return cells, counts


def _pair(a, b):
    # Both paths pay their measured prefix cost once per trial, outside the 255 observed gaps.
    x, y = a["timing"], b["timing"]
    gain = x["tpot_ms"] - y["tpot_ms"]
    warm = y["warm_ms"] - x["warm_ms"]
    k = a["injections"]
    return dict(
        native_tpot_ms=x["tpot_ms"],
        pcp_tpot_ms=y["tpot_ms"],
        saved_ms_per_token=gain,
        native_ttft_ms=x["ttft_ms"],
        pcp_ttft_ms=y["ttft_ms"],
        extra_warm_ms=warm,
        span_saved_ms=gain * g537_stats.GAPS,
        span_saved_after_warm_ms=gain * g537_stats.GAPS - warm,
        ttft_saved_after_amortized_warm_ms=x["ttft_ms"] - y["ttft_ms"] - warm / k,
        append_changed=sum(u != v for u, v in zip(a["append_outputs"], b["append_outputs"])),
        reuse_input_changed=a["reuse_input"] != b["reuse_input"],
        reuse_leaked=a["reuse_leaked"] or b["reuse_leaked"],
    )


def review(summary):
    cells, counts = _check(summary)
    by_load = summary["comparison"]["by_background"]
    pairs, groups = [], defaultdict(list)
    scores = {name: Counter() for name in ("append", "reuse", "background")}
    changed, inputs = set(), set()
    for (load, k, seed, owner), slots in sorted(cells.items()):
        for repeat in (1, 2):
            a, b = slots[f"native{repeat}"], slots[f"pcp{repeat}"]
            if seed not in by_load[str(load)][str(k)]["matched_seeds"]:
                continue
            row = dict(background=load, injections=k, seed=seed, owner=owner, repeat=repeat, **_pair(a, b))
            pairs.append(row)
            groups[load, k].append(row)
            for key, x, y in zip(a["append_inputs"], a["append_outputs"], b["append_outputs"]):
                inputs.add(key)
                if x != y:
                    changed.add(key)
            for x, y in zip(a["timing"]["events"], b["timing"]["events"]):
                counts["ttft_faster"] += y["ttft_ms"] < x["ttft_ms"]
                if None not in (x["peak_ms"], y["peak_ms"]):
                    counts["peak_pairs"] += 1
                    counts["peak_faster"] += y["peak_ms"] < x["peak_ms"]
    for block in by_load.values():
        for cell in block.values():
            for name, total in scores.items():
                total.update(cell["paired_scores"][name])
    counts.update(
        pairs=len(pairs),
        unique_inputs=len(inputs),
        inputs_changed=len(changed),
        reuse_input_changed=sum(p["reuse_input_changed"] for p in pairs),
        reuse_leaked=sum(p["reuse_leaked"] for p in pairs),
    )
    sensitivity = []
    for (load, k), group in groups.items():
        timing = by_load[str(load)][str(k)]["timing"]
        net = [p["span_saved_after_warm_ms"] for p in group]
        sensitivity.append(
            dict(
                background=load,
                injections=k,
                pairs=len(group),
                tpot_ms_per_token=timing["tpot_ms"]["mean_ms"],
                tpot_change_pct=timing["tpot_ms"]["change_pct"],
                faster_pairs=timing["tpot_ms"]["delta_ms"]["faster_pairs"],
                mean_peak_ms=timing["peak_ms"]["mean_ms"],
                mean_ttft_ms=timing["ttft_ms"]["mean_ms"],
                mean_pre16_ms=timing["pre16_ms"]["mean_ms"],
                mean_extra_warm_ms=mean(p["extra_warm_ms"] for p in group),
                mean_span_saved_ms=mean(p["span_saved_ms"] for p in group),
                mean_span_saved_after_warm_ms=mean(net),
                min_span_saved_after_warm_ms=min(net),
                mean_ttft_saved_after_amortized_warm_ms=mean(p["ttft_saved_after_amortized_warm_ms"] for p in group),
            )
        )
    return dict(counts=counts, paired_scores=scores, sensitivity=sensitivity), pairs


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("summary", type=Path)
    parser.add_argument("--csv", type=Path, help="New file for matched pairs only")
    args = parser.parse_args()
    result, rows = review(json.loads(args.summary.read_bytes()))
    if args.csv:
        require(rows, "No matched timing pairs")
        with args.csv.open("x", newline="") as output:
            writer = csv.DictWriter(output, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    print(json.dumps(result, indent=2, allow_nan=False))
