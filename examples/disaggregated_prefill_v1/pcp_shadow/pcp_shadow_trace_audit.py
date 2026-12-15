#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Read PR #19884 shadow results without starting any services. Standard library only."""

from __future__ import annotations

import argparse
import json
import math
import statistics
from collections import Counter, defaultdict
from pathlib import Path


def p95(ns):
    return sorted(ns)[math.ceil(len(ns) * 0.95) - 1] if ns else None


def summary_checks(doc):
    c = doc["comparison"]
    if not c or not c["valid"] or not c["pairs"]:
        raise ValueError("Expected a complete paired A/B summary")
    a, b = doc["arms"]["A"], doc["arms"]["B"]
    deltas = {
        k: {
            m: b[k][m] - a[k][m]
            for m in (
                "ttft_p95_ms",
                "tpot_p95_ms",
                "max_chunk_gap_ms",
                "output_tokens_per_s",
            )
        }
        for k in ("bg", "warm", "append", "all")
    }
    for key in ("bg", "all"):
        if not math.isclose(deltas[key]["tpot_p95_ms"], c[key + "_tpot_p95_delta_ms"], abs_tol=1e-6):
            raise ValueError("Inconsistent TPOT delta")
    ds = []
    for p in c["pairs"]:
        d = p["B_bg_tpot_p95_ms"] - p["A_bg_tpot_p95_ms"]
        if p["errors"] or not math.isclose(d, p["bg_tpot_p95_delta_ms"], abs_tol=1e-6):
            raise ValueError(f"Bad background pair in round {p['round']}")
        ds.append(d)
    threshold = b["all"]["tpot_p95_ms"]
    tail = b["all"]["n_tpot"] - math.ceil(0.95 * b["all"]["n_tpot"]) + 1
    # The observed runs each have eight background requests per round.
    # For every round with fewer than 20 observations, nearest-rank p95 is its maximum.
    bound = None
    highest = max(p["B_bg_tpot_p95_ms"] for p in c["pairs"])
    if b["bg"]["n_tpot"] == 8 * len(ds) and highest < threshold and b["warm"]["tpot_p95_ms"] < threshold:
        warm_n = b["warm"]["n_tpot"]
        bound = max(0, tail - (warm_n - math.ceil(0.95 * warm_n)))
    steps = defaultdict(list)
    for obs in doc["shadow"]["observations"]:
        steps[(obs["round"], obs["step"])].append(obs)
    patterns = Counter()
    total = single = 0
    for group in steps.values():
        total += sum(o["prompt"] - o["start"] for o in group)
        single += max(o["would_helper"] for o in group)
        shape = sorted((o["scheduled"], o["generating_peers"], o["reason"]) for o in group)
        patterns[str(shape)] += 1
    return dict(
        delta_B_minus_A=deltas,
        background_pairs=len(ds),
        bg_positive=sum(x > 0 for x in ds),
        bg_round_delta_median_ms=statistics.median(ds),
        output_mismatches=sum(p["output_hash_mismatches"] for p in c["pairs"]),
        B_tail_size=tail,
        B_tail_min_append_assuming_8_bg_per_round=bound,
        B_highest_round_bg_p95_ms=highest,
        shadow_first_admission_steps=len(steps),
        steps_with_concurrent_candidate=sum(
            any(t["reason"] == "candidate" and t["generating_peers"] > 0 for t in items) for items in steps.values()
        ),
        observed_step_patterns=dict(patterns),
        total_observed_suffix_tokens=total,
        hypothetical_helper_tokens_one_candidate_per_step=single,
        hypothetical_token_share=single / total if total else None,
    )


def measurements(row, limit):
    chunks = [(t, k) for t, k in row["chunks"] if k > 0]
    n = sum(k for t, k in chunks)
    if n != row["n_tokens"] or n < 2 or chunks[0][0] != row["first_ns"] or chunks[-1][0] != row["last_ns"]:
        raise ValueError("Missing token timestamps: " + row["request_id"])
    tpot = (row["done_ns"] - row["first_ns"]) / 1e6 / (n - 1)
    if not math.isclose(tpot, row["tpot_ms"], abs_tol=1e-5):
        raise ValueError("TPOT mismatch: " + row["request_id"])
    gaps = [((b - a) / 1e6, a, b) for (a, _), (b, _) in zip(chunks, chunks[1:])]
    if any(duration < 0 for duration, _, _ in gaps):
        raise ValueError("Non-monotonic client clock")
    largest = max(gaps, default=None)
    first = gaps[0][0] if gaps else None
    return dict(
        round=row["round"],
        role=row["role"],
        index=row["index"],
        request_id=row["request_id"],
        tpot_ms=tpot,
        n_tokens=n,
        first_chunk_tokens=chunks[0][1],
        first_gap_ms=first,
        max_gap_ms=largest[0] if largest else None,
        count_above=sum(g[0] > limit for g in gaps),
        done_after_last_ms=(row["done_ns"] - chunks[-1][0]) / 1e6,
        long_intervals=[(a, b) for duration, a, b in gaps if duration > limit],
    )


def describe(records, limit):
    gaps = [r["max_gap_ms"] for r in records if r["max_gap_ms"] is not None]
    after_one = [r for r in records if r["first_gap_ms"] is not None and r["first_chunk_tokens"] == 1]
    return dict(
        n=len(records),
        tpot_p95_ms=p95([r["tpot_ms"] for r in records]),
        max_gap_ms=max(gaps, default=None),
        gaps_above=sum(r["count_above"] for r in records),
        requests_above=sum(r["count_above"] > 0 for r in records),
        measurable_after_one=len(after_one),
        after_one_above=sum(r["first_gap_ms"] > limit for r in after_one),
        after_one_single_token_chunk_gap_p95_ms=p95([r["first_gap_ms"] for r in after_one]),
    )


def raw_checks(folder, doc, limit):
    files = sorted(folder.glob("*/requests.jsonl"))
    if not files:
        return None
    keyed = defaultdict(dict)
    groups = defaultdict(list)
    for path in files:
        with path.open(encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                if r["round"] == 0:
                    continue
                arm = r["arm"]
                key = (r["round"], r["role"], r["index"])
                if not r["ok"] or key in keyed[arm]:
                    raise ValueError(f"Failed or duplicate measurement {arm} {key}")
                keyed[arm][key] = r
                groups[arm].append(measurements(r, limit))
    if set(groups) != set(doc["arms"]) or keyed["A"].keys() != keyed["B"].keys():
        raise ValueError("Incomplete runs or mismatched A/B rows")
    mismatches = Counter()
    for key, x in keyed["A"].items():
        y = keyed["B"][key]
        if any(x[k] != y[k] for k in ("seed", "prompt_sha256", "n_tokens")):
            raise ValueError(f"Unpaired inputs for {key}")
        if x["output_sha256"] != y["output_sha256"]:
            mismatches[key[1]] += 1
    roles = {}
    per_round = {}
    for arm, rows in groups.items():
        roles[arm] = {}
        for role in ("all", "warm", "bg", "append"):
            group = [r for r in rows if role == "all" or r["role"] == role]
            s = describe(group, limit)
            ref = doc["arms"][arm][role]
            if s["n"] != ref["n"] or not math.isclose(s["tpot_p95_ms"], ref["tpot_p95_ms"], abs_tol=1e-5):
                raise ValueError(f"Summary does not match raw data: {arm}/{role}")
            roles[arm][role] = s
        per_round[arm] = {}
        for number in sorted({r["round"] for r in rows}):
            bg = [r for r in rows if r["round"] == number and r["role"] == "bg"]
            per_round[arm][number] = describe(bg, limit)
            intervals = [ab for r in bg for ab in r["long_intervals"]]
            for row in rows:
                if row["round"] == number and row["role"] == "append":
                    row["long_gap_overlaps_bg"] = any(
                        max(a, c) < min(b, d) for a, b in row["long_intervals"] for c, d in intervals
                    )
                    row["first_gap_overlaps_long_bg"] = (
                        any(max(a, c) < min(b, d) for a, b in row["long_intervals"][:1] for c, d in intervals)
                        if row["first_chunk_tokens"] == 1
                        and row["first_gap_ms"] is not None
                        and row["first_gap_ms"] > limit
                        else None
                    )
    b = sorted(groups["B"], key=lambda r: r["tpot_ms"], reverse=True)
    top = b[: len(b) - math.ceil(0.95 * len(b)) + 1]
    shadow = {t["request_id"]: t for t in doc["shadow"]["observations"]}
    if not set(shadow).issubset({r["request_id"] for r in groups.get("S", [])}):
        raise ValueError("Shadow IDs do not match the S traces")
    by_wave = defaultdict(list)
    for r in groups.get("S", []):
        if r["role"] != "append":
            continue
        obs = shadow.get(r["request_id"])
        if obs:
            steps = sorted({v["step"] for v in shadow.values() if v["round"] == r["round"]})
            r["first_admission_step"] = obs["step"]
            r["generating_peers"] = obs["generating_peers"]
            r["scheduled"] = obs["scheduled"]
            r["reason"] = obs["reason"]
            wave = steps.index(obs["step"]) + 1
            by_wave[f"{wave}_{obs['reason']}"].append(r)
    for rows in groups.values():
        for r in rows:
            r.pop("long_intervals")
    diffs = [
        s["max_gap_ms"] - per_round["A"][i]["max_gap_ms"]
        for i, s in per_round["B"].items()
        if s["max_gap_ms"] is not None and per_round["A"][i]["max_gap_ms"] is not None
    ]
    return dict(
        gap_threshold_ms=limit,
        groups=roles,
        background_by_round=per_round,
        median_paired_max_bg_gap_delta_ms=statistics.median(diffs) if diffs else None,
        output_hash_mismatches_by_role=dict(mismatches),
        B_slowest_roles=dict(Counter(r["role"] for r in top)),
        B_slowest=top,
        B_append=[r for r in groups["B"] if r["role"] == "append"],
        S_by_first_admission_wave_and_reason={k: describe(v, limit) for k, v in by_wave.items()},
        S_append=[r for r in groups.get("S", []) if r["role"] == "append"],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "inputs",
        type=Path,
        nargs="+",
        help="One or more summary JSON files or --mode all result directories",
    )
    parser.add_argument("--gap-ms", type=float, default=100)
    args = parser.parse_args()
    if not math.isfinite(args.gap_ms) or args.gap_ms <= 0:
        parser.error("--gap-ms must be positive")
    result = {}
    for item in args.inputs:
        path = item / "summary.json" if item.is_dir() else item
        doc = json.loads(path.read_text(encoding="utf-8"))
        result[str(item)] = {
            "summary": summary_checks(doc),
            "trace": raw_checks(item, doc, args.gap_ms) if item.is_dir() else None,
        }
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
