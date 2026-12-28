# SPDX-License-Identifier: Apache-2.0
"""Review a G5.35 summary offline. No model, accelerator or raw token logs are needed."""

import argparse
import json
from collections import Counter
from math import isclose
from pathlib import Path
from statistics import mean

import g533_windows
import g534_stats as stats
from g1_verify import require
from g535_model import EXPECTED

GAPS = sum(g533_windows.WIDTHS.values())


def _breakdown(case, repeat):
    arms = [case["arms"][arm + str(repeat)] for arm in stats.ARMS.values()]
    for arm in arms:
        g533_windows._verify(arm["windows"], arm["timing"])
    rows = {}
    for label, arm in zip(stats.ARMS, arms):
        t, gaps = arm["timing"], arm["windows"]
        rest = sum(gaps[k] * width for k, width in g533_windows.WIDTHS.items() if k != "peak")
        require(isclose(gaps["peak"], t["bg_peak_mean_ms"], abs_tol=1e-8), "Peak mismatch")
        rows[label] = dict(
            tpot=t["bg_tpot_mean_ms"],
            peak_share=gaps["peak"] / GAPS,
            other_share=rest / GAPS,
            peak=gaps["peak"],
            ttft=t["append_ttft_ms"],
            prepare=t["warm_ms"],
            prefix_gather=t["prefix_gather_ms"],
            prefix_collective=t["prefix_collective_ms"],
            mixed=t["mixed_ms"],
            kv_exchange=t["kv_exchange_ms"],
            pre16=gaps["pre16"],
            next32=gaps["next32"],
            last16=gaps["last16"],
        )
    return rows


def _review(cases):
    # Keep all quality comparisons, even if a timing window or an entire seed is excluded.
    reference = stats._timing(cases)
    quality = stats._quality(cases, set())
    eligible = {}
    for a, b in stats.CONTRASTS:
        name = f"{b}-{a}"
        eligible[name] = {}
        for turn in ("append", "reuse"):
            counts = Counter()
            for i in stats.REPEATS:
                pair = f"{stats.ARMS[a]}{i}_vs_{stats.ARMS[b]}{i}"
                counts.update(quality[pair]["quality"][turn])
            eligible[name][turn] = dict(counts)
    invalid = set(reference["mismatched_seeds"] + reference["cross_owner_mismatch_seeds"])
    missing = {c["seed"] for c in cases if any("excluded" in c["arms"][slot]["windows"] for slot in stats.SLOTS)}
    # Drop the whole seed from the decomposition if any owner or repeat lacks a window.
    rows = [_breakdown(c, i) for c in cases if c["seed"] not in invalid | missing for i in stats.REPEATS]
    result = dict(
        paired_scores=eligible,
        input_mismatch_seeds=sorted(invalid),
        incomplete_window_seeds=sorted(missing),
        window_seeds=len({c["seed"] for c in cases} - invalid - missing),
        window_pairs=len(rows),
        original_tpot=reference["timing"][stats.TPOT],
    )
    if rows:
        averages = {a: {k: mean(row[a][k] for row in rows) for k in rows[0][a]} for a in stats.ARMS}
        result["means_ms"] = averages
        result["deltas_ms"] = {
            f"{b}-{a}": {k: averages[b][k] - averages[a][k] for k in averages[a]} for a, b in stats.CONTRASTS
        }
        result["pcp_vs_native_faster_pairs"] = {
            k: sum(r["C"][k] < r["A"][k] for r in rows) for k in ("tpot", "peak", "ttft")
        }
    return result


def review(summary):
    smoke = summary.get("smoke")
    label = "G535_SMOKE_REVIEW" if smoke else "G535_REVIEW"
    require(type(smoke) is bool and summary["status"] == label, "Expected a completed G5.35 summary")
    require(all(summary["checkpoint"].get(k) == v for k, v in EXPECTED.items()), "Wrong model")
    cases = summary["cases"]
    if smoke:
        require(len(cases) == 1 and cases[0]["background"] == 4 and cases[0]["suffix"] == 4096, "Wrong smoke case")
    else:
        stats._validate(cases)
    all_trials = [arm for group in ("warmup", "cases", "drain") for c in summary[group] for arm in c["arms"].values()]
    require(sorted(a["index"] for a in all_trials) == list(range(12 if smoke else 185)), "Incomplete trial set")
    blocks = {}
    for load in sorted({c["background"] for c in cases}):
        selected = [c for c in cases if c["background"] == load]
        block = _review(selected)
        require(block["original_tpot"] == summary["by_background"][str(load)]["timing"][stats.TPOT], "TPOT mismatch")
        if not smoke:
            block["by_owner"] = {
                str(d): _review([c for c in selected if c["owner"] == d])
                for d in sorted({c["owner"] for c in selected})
            }
        blocks[str(load)] = block
    return dict(
        source_status=label,
        reuse_answer_in_append_indices=sorted(a["index"] for a in all_trials if a["reuse_leaked"]),
        by_background=blocks,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("summary", type=Path)
    print(json.dumps(review(json.loads(parser.parse_args().summary.read_bytes())), indent=2, allow_nan=False))
