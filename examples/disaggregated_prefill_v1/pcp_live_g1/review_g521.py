# SPDX-License-Identifier: Apache-2.0
"""Check G5.21 paired timings and vary the assumed fraction of prefix cost charged to append."""

import argparse
import json
from itertools import combinations, permutations
from math import isclose, isfinite
from pathlib import Path
from statistics import median

WIDTH = {"native": 1, "two": 2, "four": 4}
PAIRS = tuple(combinations(WIDTH, 2))
ORDERS = tuple(permutations(WIDTH))
AUDITS = ("audit_two", "audit_four")
METRICS = (
    "bg_append_max_gap_ms",
    "append_ttft_ms",
    "warm_ms",
    "mixed_ms",
    "kv_exchange_ms",
    "exchange_ms",
    "mixed_excluding_exchange_ms",
    "bg_tpot_mean_ms",
    "bg_pre16_ms",
    "bg_pre_mean_ms",
    "bg_peak_contribution_ms",
    "bg_other_contribution_ms",
    "session_ms",
)
ORDER_METRICS = ("bg_append_max_gap_ms", "bg_tpot_mean_ms", "full_adjusted_tpot_ms", "warm_plus_ttft_ms")


def _require(condition):
    if not condition:
        raise ValueError("Expected a complete, consistent G5.21 mirrored run with both pre-send baselines")


def _metrics(t):
    values = {key: t[key] for key in METRICS}
    _require(all(type(v) in (float, int) and isfinite(v) and v >= 0 for v in values.values()))
    _require(isclose(t["mixed_ms"], t["exchange_ms"] + t["mixed_excluding_exchange_ms"], abs_tol=1e-9))
    raw = t["bg_tpot_mean_ms"]
    _require(isclose(raw, t["bg_peak_contribution_ms"] + t["bg_other_contribution_ms"], abs_tol=1e-9))
    values["full_adjusted_tpot_ms"] = raw - t["bg_pre16_ms"]
    values["all_pre_adjusted_tpot_ms"] = raw - t["bg_pre_mean_ms"]
    values["warm_plus_ttft_ms"] = t["append_ttft_ms"] + t["warm_ms"]
    values["half_warm_plus_ttft_ms"] = t["append_ttft_ms"] + 0.5 * t["warm_ms"]
    for key in ("warm_plus_ttft_ms", "full_adjusted_tpot_ms"):
        _require(type(t[key]) in (float, int) and isclose(values[key], t[key], abs_tol=1e-9))
    return values


def _check(summary):
    _require(summary["status"] in ("G521_REVIEW", "G521_CANDIDATE", "G521_PASS"))
    counts = ("trials", "warmup_trials", "timing_trials", "audit_trials", "drain_trials")
    _require([summary[k] for k in counts] == [215, 20, 144, 48, 3])
    _require(
        summary["pcp_trials"] == 163 and summary["groups_closed"] == 3 and summary["prefix_match_basis"] == "tokens"
    )
    devices, cases = summary["devices"], summary["cases"]
    _require(len(cases) == 24 and len(devices) == len(set(devices)) == 4)
    _require(all(type(d) is int and d >= 0 for d in devices))
    # Rebuild the G5.21 schedule without importing the device runtime.
    base_seed = cases[0]["seed"] - 1
    _require(type(base_seed) is int and base_seed > 0)
    for i, row in enumerate(cases):
        iteration, case = divmod(i, 4)
        owner = devices[(3, 1, 0, 2)[case]]
        suffix = (4096, 2048)[case % 2]
        _require(
            (row["owner"], row["suffix"], row["iteration"], row["background"]) == (owner, suffix, iteration + 1, 16)
        )
        expected_seed = base_seed + case * 16 + iteration + 1 + (suffix // 2048 if case >= 2 else 0)
        _require(type(row["seed"]) is int and row["seed"] == expected_seed)
        order = ORDERS[(iteration + 3 * (case // 2)) % 6]
        _require(row["order"] == "".join(m[0].upper() for m in (*order, *order[::-1])))
        slots = [m + "1" for m in order] + [m + "2" for m in order[::-1]] + list(AUDITS)
        _require(set(row["arms"]) == set(slots))
        for j, slot in enumerate(slots):
            arm = row["arms"][slot]
            width = WIDTH[slot[6:] if slot in AUDITS else slot[:-1]]
            _require(arm["index"] == 20 + 8 * i + j and arm["prefix_audit"] is (slot in AUDITS))
            _require(type(arm["width"]) is int and arm["width"] == width and arm["shard"] == suffix // width)
            _require(arm["hot_method"] == ("native" if width == 1 else "gather"))


def _summarize(rows, key):
    values = [
        (x[key], y[key], u[key], v[key]) for (x, y, u, v), same_reuse in rows if same_reuse or key != "session_ms"
    ]
    # Average each path first, preserving the two individual comparisons for repeatability.
    deltas = [(u + v) / 2 - (x + y) / 2 for x, y, u, v in values]
    return dict(
        n=len(deltas),
        median_delta=median(deltas) if deltas else None,
        faster=sum(d < 0 for d in deltas),
        faster_twice=sum(u < x and v < y for x, y, u, v in values),
        faster_repeats=sum((u < x) + (v < y) for x, y, u, v in values),
        faster_first=sum(u < x for x, _, u, _ in values),
        faster_second=sum(v < y for _, y, _, v in values),
    )


def _contrast(cases, a, b):
    rows, orders = [], {a + "_first": [], b + "_first": []}
    slots = (a + "1", a + "2", b + "1", b + "2")
    for case in cases:
        arms, pairs = case["arms"], case["comparisons"]
        same = [pairs[f"{slots[i]}_vs_{slots[j]}"]["same_inputs"] for i, j in ((0, 1), (2, 3), (0, 2), (1, 3))]
        _require(all(p["append"] is True and type(p["reuse"]) is bool for p in same))
        entry = ([_metrics(arms[s]["timing"]) for s in slots], all(p["reuse"] for p in same))
        rows.append(entry)
        first = min((a, b), key=lambda m: arms[m + "1"]["index"])
        orders[first + "_first"].append(entry)
    sensitivity = {"0%": "append_ttft_ms", "50%": "half_warm_plus_ttft_ms", "100%": "warm_plus_ttft_ms"}
    return dict(
        timing={m: _summarize(rows, m) for m in (*METRICS, "full_adjusted_tpot_ms", "all_pre_adjusted_tpot_ms")},
        prefix_cost_sensitivity={fraction: _summarize(rows, m) for fraction, m in sensitivity.items()},
        by_first_half_order={o: {m: _summarize(group, m) for m in ORDER_METRICS} for o, group in orders.items()},
    )


def review(summary):
    """Positive deltas mean the right-hand path took longer. Never emit per-request data."""
    try:
        _check(summary)
        by_length = {}
        for suffix in (2048, 4096):
            rows = [c for c in summary["cases"] if c["suffix"] == suffix]
            by_length[str(suffix)] = {f"{a}_vs_{b}": _contrast(rows, a, b) for a, b in PAIRS}
        return dict(
            source_status=summary["status"],
            delta="right minus left (ms), median across matched inputs",
            prefix_cost_model="append_ttft_ms + fraction * warm_ms, sensitivity only, no late activation measured",
            by_length=by_length,
        )
    except (KeyError, TypeError, IndexError, OverflowError) as exc:
        raise ValueError("Malformed G5.21 summary") from exc


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("summary", type=Path)
    args = parser.parse_args()
    try:
        print(json.dumps(review(json.loads(args.summary.read_bytes())), indent=2, allow_nan=False))
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
