# SPDX-License-Identifier: Apache-2.0
"""Assess a G4C directory review without changing eligibility or promoting a timing result."""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from math import isfinite
from pathlib import Path
from statistics import mean, median

from g1_verify import require
from g4c_plan import BACKGROUNDS, LENGTHS, PAIRS, SHAPES, STREAMS, layouts, trials
from review_g4c import CORE, PEAK, REST, TPOT

ARMS = ("B1", "L")
GAP = "bg_append_max_gap_ms"
MIX = "d_mixed_ms"
TTFT = "append_ttft_ms"
PRE = "bg_pre_send_gap_ms"
BEFORE = "send_to_mix_ms"
AFTER = "mix_end_to_first_ms"
FIELDS = (*CORE, PRE, BEFORE, AFTER)


def _means(rows):
    if not rows:
        return None
    values = {k: [r["delta_ms"][k] for r in rows] for k in FIELDS}
    return {k: mean(v) if None not in v else None for k, v in values.items()}


def _balanced(groups):
    """Every group has equal weight. Never replace an empty group with an observed one."""
    if any(g is None for g in groups):
        return None
    return {k: mean(g[k] for g in groups) if all(g[k] is not None for g in groups) else None for k in FIELDS}


def _orders(rows, arms):
    return {a: _means([r for r in rows if r["first"] == a]) for a in arms}


def sensitivity(rows, arms=None):
    counts_key = "counts_b1_first_l_first" if arms is None else "order_counts"
    arms = ARMS if arms is None else arms
    orders = _orders(rows, arms)
    inputs, counts = {}, {}
    for stream in STREAMS:
        subset = [r for r in rows if r["input"] == stream]
        counts[str(stream)] = [sum(r["first"] == a for r in subset) for a in arms]
        inputs[str(stream)] = _balanced(list(_orders(subset, arms).values()))
    # Keep the original order-weighting for every deletion. A missing order makes that estimate undefined.
    deletion = {}
    for i, row in enumerate(rows):
        deletion[row["pair"]] = _balanced(list(_orders(rows[:i] + rows[i + 1 :], arms).values()))
    ranges = {}
    for k in (TPOT, GAP, MIX, TTFT):
        estimates = [g[k] for g in deletion.values() if g is not None]
        ranges[k] = [min(estimates), max(estimates)] if estimates and None not in estimates else None
    return dict(
        **{counts_key: counts},
        by_first_ms=orders,
        order_balanced_ms=_balanced(list(orders.values())),
        by_input_ms=inputs,
        input_order_balanced_ms=_balanced(list(inputs.values())),
        leave_one_out_range_ms=ranges,
        unestimable_deletions=[k for k, g in deletion.items() if g is None],
    )


def _check_rows(cell, plan):
    details = cell["details"]
    rows = details["valid_pairs"]
    dropped = details["dropped"]
    ids = [r["pair"] for r in rows] + [r["pair"] for r in dropped]
    require(
        sorted(ids) == list(range(1, PAIRS + 1))
        and len(rows) == cell["timing"]["valid"]
        and Counter(r["reason"] for r in dropped) == cell["timing"]["dropped"],
        "Invalid G4C timing partition",
    )
    for row in rows:
        ids = [plan["timing", row["pair"], a]["index"] for a in ARMS]
        require(
            row["trials"] == ids
            and row["first"] == ARMS[ids.index(min(ids))]
            and row["input"] == plan["timing", row["pair"], "B1"]["g4c_stream"],
            "Unexpected timing pair order or input",
        )
        d = row["delta_ms"]
        # Each of the four delta columns may have been rounded by 0.5 ns.
        require(
            all(isfinite(d[k]) for k in FIELDS if k != PRE or d[k] is not None)
            and abs(d[TPOT] - d[REST] - d[PEAK]) < 0.0000021
            and abs(d[TTFT] - d[BEFORE] - d[MIX] - d[AFTER]) < 0.0000021,
            "Inconsistent timing components",
        )
        for side in ("d", "h"):
            w = row["l_wait_ms"][side]
            parts = [w[k] for k in ("ids_ms", "d_to_h_kv_ms", "h_to_d_kv_ms", "last_hidden_ms")]
            require(
                all(isfinite(x) and x >= 0 for x in parts)
                and w["total_ms"] >= 0
                and abs(sum(parts) - w["total_ms"]) <= 0.001001,
                "Invalid endpoint waits",
            )
    return rows


def _describe(rows):
    waits = {}
    for side in ("d", "h"):
        endpoint = [r["l_wait_ms"][side] for r in rows]
        shares = [(w["d_to_h_kv_ms"] + w["h_to_d_kv_ms"]) / w["total_ms"] if w["total_ms"] else None for w in endpoint]
        waits[side] = dict(
            median_ms=median(w["total_ms"] for w in endpoint) if endpoint else None,
            median_kv_fraction=median(shares) if shares and None not in shares else None,
        )
    ds = [r["delta_ms"] for r in rows]
    return dict(
        pairs=len(rows),
        lower={k: sum(d[k] < 0 for d in ds) for k in (TPOT, GAP, MIX, TTFT)},
        same_direction_as_tpot={k: sum(d[TPOT] * d[k] > 0 for d in ds) for k in (REST, PEAK)},
        covering_gap_observed=sum(d["covering_gap_ms"] is not None for d in ds),
        covering_gap_delta_equals_longest=sum(d["covering_gap_ms"] == d[GAP] for d in ds),
        endpoint_waits=waits,
    )


def _repeats(event, plan):
    phase, pair, stream = event["phase"], event["pair"], event["g4c_stream"]
    require(
        event["trials"] == [plan[phase, pair, arm]["index"] for arm in ARMS]
        and stream == plan[phase, pair, "B1"]["g4c_stream"]
        and event["same_input"] is True,
        "Unmatched G4C event",
    )
    matches = {}
    for i, arm in enumerate(ARMS):
        control = event["controls"][arm]
        observations = control["observations"]
        eligible = sorted(
            t["index"]
            for (p, j, a), t in plan.items()
            if p == phase and j != pair and a == arm and t["g4c_stream"] == stream
        )
        require(
            sorted(x["trial"] for x in observations) == eligible and control["eligible"] == len(eligible),
            "Invalid same-arm controls",
        )
        matches[arm] = [
            x["trial"]
            for x in observations
            if x["output"] == "opposite"
            and x["mixed_position"] is not None
            and [x["mixed_position"]] == event["mixed_positions"][1 - i]
        ]
    return matches


def _branches(cell, plan, counters):
    after = []
    for phase in ("trace", "warmup", "timing"):
        data = cell["details"]["events"][phase]
        seen = set()
        for event in data["details"]:
            key = (event["pair"], event["stream"])
            require(event["phase"] == phase and key not in seen, "Duplicate or misplaced branch")
            seen.add(key)
            matches = _repeats(event, plan)
            row = counters[phase]
            row["changed"] += 1
            row["before_both_sends"] += int(all(event["received_before_send"]))
            row["with_controls"] += int(any(c["eligible"] for c in event["controls"].values()))
            row["opposite_output_and_position_seen"] += int(any(matches.values()))
            if event["vs_mixed"] == ["after", "after"]:
                row["after_both_mix"] += 1
                row["after_same_position"] += int(event["alignment"] == "same")
                after.append(
                    dict(
                        phase=phase,
                        pair=key[0],
                        stream=key[1],
                        input=event["g4c_stream"],
                        trials=event["trials"],
                        first_output=event["first_output"],
                        positions=event["mixed_positions"],
                        matching_repeats=matches,
                    )
                )
        require(len(seen) == data["changed"], "Missing branch details")
    return after


def analyze(review):
    require(
        review["source"] == "run_directory"
        and review["status"] in ("G4C_REVIEW", "G4C_PASS")
        and len(review["cells"]) == len(SHAPES),
        "Expected review_g4c.py output generated from a full run directory",
    )
    sequence = trials(
        dict(
            g3=True,
            g4c=True,
            lengths=list(LENGTHS),
            backgrounds=list(BACKGROUNDS),
            pairs=PAIRS,
            frozen_rows=layouts(),
        )
    )
    cells, branches, pooled = [], defaultdict(Counter), defaultdict(list)
    for index, cell in enumerate(review["cells"]):
        u, n = SHAPES[index]
        require((cell["suffix"], cell["background"]) == (u, n), "Unexpected G4C shape")
        plan = {(t["phase"], t["pair"], t["append_arm"]): t for t in sequence if t["cell"] == index}
        rows = _check_rows(cell, plan)
        stats = sensitivity(rows)
        for key, value in cell["timing"].get("balanced_ms", {}).items():
            means = stats["order_balanced_ms"]
            require(
                (means is None and value is None) or (means is not None and abs(value - means[key]) < 0.0000021),
                "Inconsistent order-balanced delta",
            )
        cells.append(
            dict(suffix=u, background=n, after_mix=_branches(cell, plan, branches), **stats, **_describe(rows))
        )
        pooled[u].extend(rows)
    total = _describe([r for rows in pooled.values() for r in rows])
    require(total["pairs"] == review["totals"]["timed_valid"], "Inconsistent timing total")
    return dict(
        status=review["status"],
        branches=branches,
        overall=total,
        by_suffix={str(u): _describe(rows) for u, rows in pooled.items()},
        cells=cells,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("review", type=Path, help="Complete G4C directory review JSON")
    try:
        result = analyze(json.loads(parser.parse_args().review.read_text()))
        print(json.dumps(result, allow_nan=False, indent=2))
    except (OSError, KeyError, ValueError, IndexError, TypeError, AttributeError) as exc:
        parser.error(f"Cannot analyze G4C review: {exc}")
