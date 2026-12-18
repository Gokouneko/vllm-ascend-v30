# SPDX-License-Identifier: Apache-2.0
"""Compare the assigned runs and the original strict matches separately, with a native repeat."""

from __future__ import annotations

from collections import Counter
from math import isfinite
from statistics import median

from analyze_g4c import FIELDS, GAP, MIX, TTFT, sensitivity
from g1_verify import require
from g2_audit import compare_rows
from g4f_plan import ARMS, PAIRS, STREAMS
from g34_verify import _eligibility
from review_g3 import _relation
from review_g4c import CORE, TPOT, _arm, _waits

CONTRASTS = (("B1", "R"), ("B1", "L"), ("B1", "E"), ("B1", "H0"), ("B1", "U"), ("L", "E"), ("L", "H0"), ("H0", "U"))
MAIN = (TPOT, GAP, TTFT, MIX)


def measure(item, worker):
    """Keep the original per-run boundaries, including windows missing due to merged chunks."""
    t = item["summary"]
    values = _arm(dict(item, worker=worker))
    values["bg_tpot_p95_ms"] = t["metrics"]["bg_tpot_p95_ms"]
    require(
        all(v is None or isfinite(v) for v in values.values())
        and all(values[k] is not None for k in (TPOT, TTFT, MIX)),
        "Invalid G4F timing",
    )
    record = dict(index=t["index"], metrics=values)
    if t["mode"] == "C":
        record["waits"] = _waits(item)
    return record


def _branches(a, b):
    # Export positions and timing only. Never include actual token IDs or any request text.
    events = []
    for m in compare_rows(a["turns"], b["turns"])["mismatches"]:
        if m["field"] != "output_ids":
            continue
        pos = m["position"]
        event = dict(turn=m["turn"], first_output=pos)
        if m["turn"] == "bg":
            i = m["index"]
            rows = [r["mixed"][i] for r in (a, b)]
            event.update(
                stream=i,
                positions=[r["mixed_positions"] for r in rows],
                received_before_send=[pos < r["before_send"] for r in rows],
                vs_mixed=[_relation(pos, r) for r in rows],
            )
        events.append(event)
    return events


def _pair(group, arms):
    left, right = (group[label] for label in arms)
    a, b = left["summary"], right["summary"]
    ids = [a["index"], b["index"]]
    require(
        (a["g4f_arm"], b["g4f_arm"]) == arms
        and a["index"] != b["index"]
        and all(a[k] == b[k] for k in ("cell", "phase", "pair", "g4c_stream", "suffix", "background")),
        "Cross-group comparison",
    )
    x, y = left["measurement"]["metrics"], right["measurement"]["metrics"]
    delta = {k: y[k] - x[k] if x[k] is not None and y[k] is not None else None for k in FIELDS}
    reason = _eligibility(left, right)
    events = _branches(left, right) if reason else []
    if not reason and any(delta[k] is None for k in CORE):
        reason = "missing_timing"
    return dict(
        pair=a["pair"],
        input=a["g4c_stream"],
        first=arms[ids.index(min(ids))],
        trials=ids,
        delta_ms=delta,
        excluded=reason,
        events=events,
    )


def _stats(rows, arms):
    result = sensitivity(rows, arms)
    result.update(pairs=len(rows), lower={}, median_abs_ms={}, median_ms={})
    for field in MAIN:
        values = [row["delta_ms"][field] for row in rows]
        measurable = bool(values) and None not in values
        result["lower"][field] = sum(x < 0 for x in values) if measurable else None
        result["median_ms"][field] = median(values) if measurable else None
        result["median_abs_ms"][field] = median(abs(x) for x in values) if measurable else None
    return result


def contrast(groups, arms, *, pairs=PAIRS):
    warmup, *rows = [_pair(g, arms) for g in groups]
    require(
        warmup["pair"] == 0
        and [r["pair"] for r in rows] == list(range(1, pairs + 1))
        and Counter((r["input"], r["first"]) for r in rows) == {(s, a): pairs // 4 for s in STREAMS for a in arms},
        "Unbalanced G4F contrast",
    )
    matched = [r for r in rows if r["excluded"] is None]
    return dict(
        warmup=warmup,
        rows=rows,
        all=_stats(rows, arms),
        matched=_stats(matched, arms),
        dropped=Counter(r["excluded"] for r in rows if r["excluded"]),
        background_output_changes=sum(e["turn"] == "bg" for r in rows for e in r["events"]),
        target_output_changes=sum(e["turn"] != "bg" for r in rows for e in r["events"]),
    )


def summarize(groups, *, arms=ARMS, pairs=PAIRS, contrasts=CONTRASTS):
    require(len(groups) == pairs + 1 and all(set(g) == set(arms) for g in groups), "Missing G4F runs")
    comparisons = {f"{a}_vs_{b}": contrast(groups, (a, b), pairs=pairs) for a, b in contrasts}
    measurements = [
        dict(
            pair=g["B1"]["summary"]["pair"],
            input=g["B1"]["summary"]["g4c_stream"],
            arms={arm: g[arm]["measurement"] for arm in arms},
        )
        for g in groups
    ]
    review = any(c["dropped"] or c["warmup"]["excluded"] for c in comparisons.values())
    return dict(contrasts=comparisons, measurements=measurements, status="REVIEW" if review else "OK")


def totals(cells, *, contrasts=CONTRASTS):
    results = {}
    for a, b in contrasts:
        name = f"{a}_vs_{b}"
        rows = [cell["contrasts"][name] for cell in cells]
        results[name] = dict(
            planned=sum(x["all"]["pairs"] for x in rows),
            valid=sum(x["matched"]["pairs"] for x in rows),
            dropped=sum((Counter(x["dropped"]) for x in rows), Counter()),
            background_output_changes=sum(x["background_output_changes"] for x in rows),
            target_output_changes=sum(x["target_output_changes"] for x in rows),
        )
    return results
