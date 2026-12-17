# SPDX-License-Identifier: Apache-2.0
"""Build the frozen eligibility evidence and independent order-stratified validation summaries."""

from __future__ import annotations

from collections import Counter
from statistics import mean, median

from g4_runtime import policy
from g32_plan import FOCUS
from g34_plan import STAGES
from g34_verify import _eligibility, _trace_pairs

FIELDS = (
    policy.TPOT,
    *policy.BENEFITS,
    "bg_tpot_without_peak_ms",
    "bg_tpot_minus_pre_ms",
    "bg_first32_minus_pre_ms",
    "bg_pre_send_gap_ms",
)
COLUMNS = ("b1_ms", "candidate_ms", "delta_ms", "wins", "b1_first_ms", "candidate_first_ms", "balanced_mean_ms")


def _display(value):
    return round(value, 6) if value is not None else None


def _stat(values):
    if not values or any(x is None or y is None for x, y, _ in values):
        return None, [None, None]
    ds = [y - x for x, y, _ in values]
    orders = [[y - x for x, y, first in values if first == flag] for flag in (True, False)]
    centers = [median(v) if v else None for v in orders]
    balanced = mean(mean(v) for v in orders) if all(orders) else None
    row = [
        median(x for x, _, _ in values),
        median(y for _, y, _ in values),
        median(ds),
        sum(v < 0 for v in ds),
        *centers,
        balanced,
    ]
    return [_display(v) for v in row], centers


def timing(pairs):
    ok, dropped = [], []
    for left, right in pairs:
        reason = _eligibility(left, right)
        a, b = left["summary"], right["summary"]
        if not reason and any(r["metrics"][k] is None for r in (a, b) for k in (*policy.BENEFITS, policy.TPOT)):
            reason = "missing_timing"
        if reason:
            dropped.append(dict(pair=a["pair"], reason=reason))
        else:
            ok.append((a, b))
    stats, by_order = {}, {}
    for field in FIELDS:
        values = [(a["metrics"][field], b["metrics"][field], a["index"] < b["index"]) for a, b in ok]
        stats[field], by_order[field] = _stat(values)
    summary = dict(
        valid=[a["pair"] for a, _ in ok],
        b1_first=[a["pair"] for a, b in ok if a["index"] < b["index"]],
        dropped=dropped,
        metrics=stats,
        tpot_deltas_ms=[_display(b["metrics"][policy.TPOT] - a["metrics"][policy.TPOT]) for a, b in ok],
    )
    return summary, by_order


def _unsafe(dropped):
    return any(r["reason"] in ("target_changed", "background_changed") for r in dropped)


def trace_summary(trace, stages):
    aligned = _trace_pairs(trace, stages)
    focus = aligned.pop("focus")
    valid = [p["later"] for p in focus if not p["excluded"]]
    aligned["focus"] = [
        dict(
            pair=p["group"],
            excluded=p["excluded"],
            first_output=p["first_output"],
            first_later_hidden=p.get("later", {}).get("hidden"),
        )
        for p in focus
    ]
    aligned["pair_exclusions"] = [
        dict(pair=a["summary"]["pair"], reason=reason) for a, b in trace if (reason := _eligibility(a, b))
    ]
    return aligned, valid


def calibrate(trace, measured, n, *, stages=STAGES):
    aligned, valid = trace_summary(trace, stages)
    timing_report, by_order = timing(measured)
    unsafe = (
        _unsafe(aligned["pair_exclusions"])
        or _unsafe(timing_report["dropped"])
        or aligned["aligned"] != aligned["same_output_hidden_kv"]
        or aligned["aligned"] != aligned["same_all_stages"]
        or any(type(row["hidden"]) is int for row in valid)
    )
    evidence = dict(
        aligned=aligned["aligned"],
        focus_checked=n <= FOCUS or bool(valid) and all(row["hidden"] is None for row in valid),
        unsafe=unsafe,
        pairs=len(timing_report["valid"]),
        by_order={f: by_order[f] for f in (*policy.BENEFITS, policy.TPOT)},
    )
    return aligned, timing_report, evidence


def validate(pairs):
    summary, by_order = timing(pairs)
    decisions = [right["summary"]["decision"] for _, right in pairs]
    waits = [
        right["summary"]["admission_wait_ms"] for _, right in pairs if right["summary"]["admission_wait_ms"] is not None
    ]
    signs = by_order[policy.TPOT]
    # Keep the held-out conclusion separate from the rule that selected PCP.
    if all(d["mode"] == "B1" for d in decisions):
        outcome = "native_control"
    elif len(summary["valid"]) < 3 or None in signs:
        outcome = "insufficient_pairs"
    elif any(max(by_order[field]) >= 0 for field in policy.BENEFITS):
        outcome = "mixed_step_uncertain"
    elif max(signs) >= 0:
        outcome = "tpot_uncertain"
    else:
        outcome = "lower_in_both_orders"
    summary.update(
        outcome=outcome,
        modes=Counter(d["mode"] for d in decisions),
        reasons=Counter(d["reason"] for d in decisions),
        admission_wait_ms=_display(median(waits)) if waits else None,
        tpot_lower_both_orders=None if None in signs else max(signs) < 0,
    )
    return summary
