# SPDX-License-Identifier: Apache-2.0
"""Offline G5.31/32 review of measured TPOT and the cost of preparing KV before the next turn is known."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
from collections import Counter
from itertools import product
from pathlib import Path
from statistics import mean, median

GRIDS = {
    "G531": (595, (2048, 3072, 4096), (4, 8, 16)),
    "G532": (529, (2560, 3072, 3584, 4096), (4, 16)),
}
PAIRS = ("native1_vs_pcp1", "native2_vs_pcp2", "native1_vs_native2", "pcp1_vs_pcp2")
METRICS = {
    "tpot": "bg_tpot_mean_ms",
    "base": "bg_pre16_ms",
    "adjusted": "full_adjusted_tpot_ms",
    "gap": "bg_append_max_gap_ms",
    "ttft": "append_ttft_ms",
    "warm": "warm_ms",
    "budget": "warm_plus_ttft_ms",
}
CUTOFF = 3072


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _row(case):
    if not all(case["comparisons"][key]["same_inputs"]["append"] for key in PAIRS):
        return None
    arms = {}
    for slot in ("native1", "native2", "pcp1", "pcp2"):
        timing = case["arms"][slot]["timing"]
        t = {k: timing[field] for k, field in METRICS.items()}
        if t["base"] is None and t["adjusted"] is None:
            return None
        _require(all(type(v) in (int, float) and math.isfinite(v) for v in t.values()), "Invalid timing")
        _require(t["tpot"] > 0, "Nonpositive TPOT")
        _require(math.isclose(t["tpot"] - t["base"], t["adjusted"], abs_tol=1e-8), "TPOT baseline mismatch")
        _require(math.isclose(t["ttft"] + t["warm"], t["budget"], abs_tol=1e-8), "Prefix budget mismatch")
        peak = timing.get("bg_peak_contribution_ms")
        other = timing.get("bg_other_contribution_ms")
        if peak is not None and other is not None:
            _require(math.isclose(peak + other, t["tpot"], abs_tol=1e-8), "Peak contribution mismatch")
            t["peak_share"] = peak
            t["other_share"] = other
        arms[slot] = t
    result = {"suffix": case["suffix"], "background": case["background"], "owner": case["owner"], "seed": case["seed"]}
    for key in set.intersection(*(set(a) for a in arms.values())):
        a, b = (mean(arms[f"{arm}{i}"][key] for i in (1, 2)) for arm in ("native", "pcp"))
        result[key] = (a, b, b - a)
    result["twice"] = all(arms[f"pcp{i}"]["tpot"] < arms[f"native{i}"]["tpot"] for i in (1, 2))
    return result


def _ratio(cost, saving):
    # More than one means that even a certain, single follow-up would not break even.
    return max(0, cost) / saving if saving > 0 else None


def _cell(rows, length, load):
    result = dict(
        suffix=length,
        background=load,
        n=len(rows),
        faster=sum(r["tpot"][2] < 0 for r in rows),
        twice=sum(r["twice"] for r in rows),
    )
    for metric in (*METRICS, "peak_share", "other_share"):
        if metric not in METRICS:
            result[f"delta_{metric}_ms"] = (
                mean(r[metric][2] for r in rows) if rows and all(metric in r for r in rows) else None
            )
            continue
        for i, arm in enumerate(("local", "pcp", "delta")):
            result[f"{arm}_{metric}_ms"] = mean(r[metric][i] for r in rows) if rows else None
        result[f"median_delta_{metric}_ms"] = median(r[metric][2] for r in rows) if rows else None
    result["pct_tpot"] = 100 * result["delta_tpot_ms"] / result["local_tpot_ms"] if rows else None
    result["break_even_fraction"] = _ratio(result["delta_warm_ms"], -result["delta_ttft_ms"]) if rows else None
    return result


def _policy(rows, total):
    _require(rows, "No matched append measurements with complete baselines")
    selected = [r for r in rows if r["suffix"] >= CUTOFF]
    n = len(rows)
    local = mean(r["tpot"][0] for r in rows)
    delta = sum(r["tpot"][2] for r in selected) / n
    # Unknown future: all sessions incur the incremental preparation cost. Only
    # eligible follow-ups receive the append saving, weighted by the full grid.
    prep = mean(r["warm"][2] for r in rows)
    saved = -sum(r["ttft"][2] for r in selected) / n
    deltas = {
        k: sum(r[k][2] for r in selected) / n if all(k in r for r in selected) else None
        for k in ("peak_share", "other_share")
    }
    stability = {}
    if n == total:
        seeds = sorted({r["seed"] for r in rows})
        for metric in ("tpot", "adjusted", "budget", "gap"):
            values = [mean(r[metric][2] if r["suffix"] >= CUTOFF else 0 for r in rows if r["seed"] == s) for s in seeds]
            omitted = [(sum(values) - v) / (len(values) - 1) for v in values]
            stability[metric] = dict(
                n=len(values),
                faster=sum(v < 0 for v in values),
                leave_one_out_min_ms=min(omitted),
                leave_one_out_max_ms=max(omitted),
            )
    return dict(
        cutoff=CUTOFF,
        scored=n,
        excluded=total - n,
        enabled=len(selected),
        local_tpot_ms=local,
        selected_tpot_ms=local + delta,
        delta_tpot_ms=delta,
        pct_tpot=100 * delta / local,
        faster=sum(r["tpot"][2] < 0 for r in selected),
        slower=sum(r["tpot"][2] > 0 for r in selected),
        delta_adjusted_ms=sum(r["adjusted"][2] for r in selected) / n,
        delta_gap_ms=sum(r["gap"][2] for r in selected) / n,
        local_gap_ms=mean(r["gap"][0] for r in rows),
        selected_gap_ms=mean(r["gap"][int(r["suffix"] >= CUTOFF)] for r in rows),
        stability=stability,
        delta_peak_share_ms=deltas["peak_share"],
        delta_other_share_ms=deltas["other_share"],
        charged_ms=sum(r["budget"][2] for r in selected) / n,
        ready_ms=-saved,
        preparation_ms=prep,
        all_prepared_ms=prep - saved,
        break_even_fraction=_ratio(prep, saved),
        cost_by_followup_pct_ms={str(p): prep - saved * p / 100 for p in (0, 50, 75, 80, 90, 95, 100)},
    )


def reduce_summary(d):
    stage, _, state = d["status"].partition("_")
    _require(stage in GRIDS and state in ("PASS", "CANDIDATE", "REVIEW"), "Expected a completed G5.31 or G5.32 run")
    trials, lengths, loads = GRIDS[stage]
    cases = d["cases"]
    _require(d["trials"] == trials and len(cases) == 12 * len(lengths) * len(loads), "Unexpected trial or case count")
    owners = sorted({c["owner"] for c in cases})
    _require(len(owners) == 2, "Expected two owners")
    keys = Counter((c["owner"], c["iteration"], c["suffix"], c["background"]) for c in cases)
    expected = Counter(product(owners, range(1, 7), lengths, loads))
    _require(keys == expected, "Incomplete or repeated grid cells")
    seeds = {(c["owner"], c["iteration"], c["seed"]) for c in cases}
    _require(len(seeds) == len({s for _, _, s in seeds}) == 12, "Unmatched or reused seed")
    orders = Counter((c["owner"], c["suffix"], c["background"], c["order"]) for c in cases)
    _require(
        orders == Counter(dict.fromkeys(product(owners, lengths, loads, ("ABBA", "BAAB")), 3)), "Unbalanced orders"
    )
    rows = [r for c in cases if (r := _row(c)) is not None]
    policy = _policy(rows, len(cases))
    # Prefer an explicit error if the independent arithmetic disagrees with the original scorer.
    if "policy" in d:
        source = d["policy"]["charged"] if stage == "G531" else d["policy"]
        fixed = source["scores"][f"from_{CUTOFF}"]
        _require(source["scored"] == len(rows) and fixed["enabled"] == policy["enabled"], "Policy coverage mismatch")
        for key, field in (
            ("delta_tpot_ms", "tpot"),
            ("delta_gap_ms", "gap"),
            ("charged_ms", "budget"),
            ("ready_ms", "ttft"),
        ):
            _require(
                math.isclose(policy[key], fixed["timing"][METRICS[field]]["mean_delta"], abs_tol=1e-8),
                f"Policy score mismatch for {key}",
            )
    cells = [
        _cell([r for r in rows if r["suffix"] == n and r["background"] == b], n, b) for n, b in product(lengths, loads)
    ]
    by_length = [_cell([r for r in rows if r["suffix"] == n], n, None) for n in lengths]
    return dict(
        source_status=d["status"],
        policy=policy,
        cells=cells,
        by_length=by_length,
        paired_quality=d.get("policy", {}).get("paired_quality"),
    )


def _save(path, data):
    if path.exists():
        _require(path.read_bytes() == data, f"Different existing output: {path}. Use --out-dir.")
    else:
        with path.open("xb") as f:
            f.write(data)
    print(path)


def export(source, out_dir=None, *, windows=False):
    path = source / "summary.json" if source.is_dir() else source
    data = path.read_bytes()
    summary = json.loads(data)
    report = reduce_summary(summary)
    stage = report["source_status"].split("_")[0].lower()
    digest = hashlib.sha256(data).hexdigest()
    manifest = (
        path.with_name(f"pcp-live-{stage}-run1-summary.json.sha256")
        if path.name == "summary.json"
        else path.with_name(path.name + ".sha256")
    )
    if manifest.is_file():
        checks = [s.split()[0] for s in manifest.read_text().splitlines() if s.strip().endswith(".json")]
        _require(checks == [digest], "Source SHA-256 mismatch")
    report.update(source_sha256=digest, checked_manifest=manifest.is_file())
    out = out_dir or path.parent
    out.mkdir(parents=True, exist_ok=True)
    stem = f"pcp-live-g533-{stage}"
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=list(report["cells"][0]))
    writer.writeheader()
    writer.writerows(report["cells"] + report["by_length"])
    _save(out / (stem + "-tpot.csv"), buf.getvalue().encode("utf-8-sig"))
    _save(out / (stem + "-summary.json"), (json.dumps(report, allow_nan=False, indent=2) + "\n").encode())
    if windows:
        from g533_windows import review

        detailed = review(path.parent, [c for c in summary["cases"] if _row(c) is not None])
        detailed.update(source_sha256=digest, source_status=report["source_status"])
        _save(
            out / (stem + "-windows.json"),
            (json.dumps(detailed, allow_nan=False, separators=(",", ":")) + "\n").encode(),
        )
    p = report["policy"]
    print(
        f"Cutoff {CUTOFF}, {p['enabled']}/{p['scored']} enabled. Mean background TPOT: "
        f"{p['local_tpot_ms']:.4f} -> {p['selected_tpot_ms']:.4f} ms/token"
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source", type=Path, help="G5.31 or G5.32 run directory or uncompressed summary JSON")
    cli.add_argument("--out-dir", type=Path, help="Defaults to the source directory")
    cli.add_argument(
        "--windows", action="store_true", help="Use per-trial requests.jsonl files to partition all 127 intervals"
    )
    args = cli.parse_args()
    export(args.source, args.out_dir, windows=args.windows)
