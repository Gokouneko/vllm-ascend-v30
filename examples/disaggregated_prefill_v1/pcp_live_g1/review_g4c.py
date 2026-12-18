# SPDX-License-Identifier: Apache-2.0
"""Review a compact G4C summary or reconstruct the full run. Standard library only, no engine startup."""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from math import isclose, isfinite
from pathlib import Path
from statistics import mean, median

import g4c_verify
from g1_verify import require
from g3_metrics import step_timing
from g4_metrics import COLUMNS
from g4_plan import SHAPES
from g4c_events import events
from g4c_plan import BACKGROUNDS, LENGTHS, PAIRS, layouts, trials
from g32_plan import FOCUS

TPOT = "bg_tpot_mean_ms"
PEAK = "bg_peak_excess_ms"
REST = "bg_tpot_without_peak_ms"
ORDER = ("b1_first", "l_first")
CORE = (TPOT, PEAK, REST, "bg_append_max_gap_ms", "append_ttft_ms", "d_mixed_ms")


def _center(values):
    return dict(
        pairs=len(values), lower=sum(x < 0 for x in values), median_ms=round(median(values), 6) if values else None
    )


def _close(a, b):
    # The summary independently rounds each column and the per-pair deltas to six decimal places.
    return (a is None and b is None) or (a is not None and b is not None and isclose(a, b, rel_tol=0, abs_tol=0.000002))


def _timing(cell, schedule, pooled):
    t = cell["timing"]
    valid, deltas = t["valid"], t["tpot_deltas_ms"]
    dropped = [x["pair"] for x in t["dropped"]]
    require(
        sorted(valid + dropped) == list(range(1, PAIRS + 1))
        and sorted(valid) == valid
        and len(deltas) == len(valid)
        and all(isfinite(x) for x in deltas),
        "Invalid timing pairs",
    )
    first = [i for i in valid if schedule[i]["append_arm"] == "B1"]
    require(
        t["b1_first"] == first and t["order_counts"] == [len(first), len(valid) - len(first)], "Invalid timing order"
    )
    require(set(t["by_stream"]) == {"1", "2"}, "Missing timing input")
    for key, group in t["by_stream"].items():
        ids = [i for i in valid if schedule[i]["g4c_stream"] == int(key)]
        count = sum(i in first for i in ids)
        require(group["valid"] == ids and group["order_counts"] == [count, len(ids) - count], "Invalid input groups")
    orders = [[d for i, d in zip(valid, deltas) if (i in first) == flag] for flag in (True, False)]
    for name, values in zip(ORDER, orders):
        pooled[name].extend(values)
    report = dict(
        valid=len(valid),
        dropped=Counter(x["reason"] for x in t["dropped"]),
        by_order={name: _center(v) for name, v in zip(ORDER, orders)},
        outcome=t["outcome"],
    )
    if not valid:
        require(all(t["metrics"][k] is None for k in CORE), "Unexpected statistics without valid pairs")
        return report
    metrics = {}
    for k in CORE:
        row = t["metrics"][k]
        require(len(row) == len(COLUMNS) and all(x is None or isfinite(x) for x in row), "Bad G4C metric")
        metrics[k] = dict(zip(COLUMNS, row))
    actual = metrics[TPOT]
    balanced = mean(mean(v) for v in orders) if all(orders) else None
    require(
        _close(actual["delta_ms"], median(deltas))
        and _close(actual["balanced_mean_ms"], balanced)
        and all(
            _close(actual[k], median(v) if v else None) for k, v in zip(("b1_first_ms", "candidate_first_ms"), orders)
        )
        and sum(x < 0 for x in deltas) <= actual["wins"] <= sum(x <= 0 for x in deltas),
        "Inconsistent TPOT deltas",
    )
    parts = {k: metrics[k]["balanced_mean_ms"] for k in (TPOT, PEAK, REST)}
    if balanced is not None:
        require(_close(parts[TPOT], parts[PEAK] + parts[REST]), "Non-additive order-balanced TPOT")
    else:
        require(all(value is None for value in parts.values()), "Cannot balance one order")
    # Use means only for additive accounting. Medians of separate differences need not add.
    report.update(
        balanced_ms=parts,
        paired_median_ms={k: v["delta_ms"] for k, v in metrics.items()},
        lower={k: v["wins"] for k, v in metrics.items()},
        candidate_medians=t["candidate_medians"],
    )
    return report


def _verdict(cell):
    """Retain review reasons even if every eligible sample matches."""
    inputs = {}
    for stream, check in cell["inputs"].items():
        inputs[stream] = dict(
            status=check["status"],
            reasons=check["review_reasons"],
            append_complete=check["append"]["complete_match"],
            projections_complete=check["projections"]["complete_match"],
            later_hidden=[
                dict(stream=FOCUS, **item)
                for item in check.get("focus", [])
                if item.get("first_later_hidden") is not None or item.get("tail", {}).get("first_hidden") is not None
            ],
        )
    return dict(
        status=cell["status"], reasons=cell["review_reasons"], warmup_exclusion=cell["warmup_exclusion"], inputs=inputs
    )


def _branches(changes, mixed, received):
    positions = changes.get("vs_mixed", {})
    before = changes.get("received_before_send", {})
    require(sum(positions.values()) == changes["changed"] == sum(before.values()), "Missing branch evidence")
    mixed.update(positions)
    received.update(before)


def summarize(report):
    """Accept the original G4C compact format. Never promote a dropped sample or alter its verdict."""
    require(
        report["status"] in ("G4C_PASS", "G4C_REVIEW")
        and not report["errors"]
        and report["bg_output"] == 128
        and tuple(report["metric_columns"]) == COLUMNS
        and (report["lengths"], report["backgrounds"]) == (list(LENGTHS), list(BACKGROUNDS))
        and report["frozen_rows"] == layouts()
        and len(report["cells"]) == len(SHAPES),
        "Expected a complete G4C summary with the frozen configuration",
    )
    plan = trials(
        dict(
            g3=True, g4c=True, pairs=PAIRS, lengths=list(LENGTHS), backgrounds=list(BACKGROUNDS), frozen_rows=layouts()
        )
    )
    require(
        report["trials_completed"] == len(plan) and report["pairs"] == dict(Counter(t["phase"] for t in plan[::2])),
        "Incomplete G4C schedule",
    )
    pooled = defaultdict(list)
    totals, exclusions, dropped, wins = Counter(), Counter(), Counter(), Counter()
    mixed = {p: Counter() for p in ("trace", "timing")}
    received = {p: Counter() for p in mixed}
    examples = []
    missing = []
    cells = []
    for index, cell in enumerate(report["cells"]):
        shape = SHAPES[index]
        require(
            (cell["cell"], cell["suffix"], cell["background"]) == (index, *shape) and set(cell["inputs"]) == {"1", "2"},
            "Invalid load or input keys",
        )
        schedule = {x["pair"]: x for x in plan[::2] if x["cell"] == index and x["phase"] == "timing"}
        timing = _timing(cell, schedule, pooled)
        totals.update(timed_valid=timing["valid"], timed_dropped=sum(timing["dropped"].values()))
        dropped.update(timing["dropped"])
        wins.update(timing.get("lower", {}))
        _branches(cell["timing"]["branches"], mixed["timing"], received["timing"])
        counts = Counter()
        for stream, check in cell["inputs"].items():
            a = check["append"]["paired"]
            d = check["decode"]
            p = d["paired"]
            require(
                a["comparisons"] == 2
                and p["comparisons"] == 2 * shape[1]
                and len(d["aligned_by_stream"]) == shape[1]
                and sum(d["aligned_by_stream"]) == p["aligned"] == d["aligned"]
                and p["aligned"] + sum(p.get("excluded", {}).values()) == p["comparisons"],
                "Invalid precision coverage",
            )
            exclusions.update(p.get("excluded", {}))
            missing.extend([*shape, int(stream), i] for i, v in enumerate(d["aligned_by_stream"]) if v == 0)
            counts.update(
                append_pairs=a["comparisons"],
                append_matched=a["matched"],
                decode_planned=p["comparisons"],
                decode_aligned=p["aligned"],
                decode_matched=d["same_output_hidden_kv"],
                decode_changed=p["changed"],
                same_all_stages=d["same_all_stages"],
            )
            changes = check["branches"]
            _branches(changes, mixed["trace"], received["trace"])
            for event in changes.get("examples", []):
                examples.append(dict(suffix=shape[0], background=shape[1], input=int(stream), **event))
        totals.update(counts)
        cells.append(dict(suffix=shape[0], background=shape[1], verdict=_verdict(cell), accuracy=counts, timing=timing))
    for key in (
        "append_pairs",
        "append_matched",
        "decode_planned",
        "decode_aligned",
        "decode_matched",
        "timed_valid",
        "timed_dropped",
    ):
        require(totals[key] == report["totals"][key], f"Inconsistent G4C total: {key}")
    return dict(
        source="summary",
        status=report["status"],
        totals=totals,
        trace_excluded=exclusions,
        missing_shape_input_stream=missing,
        first_change_vs_mixed=mixed,
        received_before_send=received,
        trace_examples=examples,
        timing_dropped=dropped,
        lower=wins,
        pooled_order={k: _center(pooled[k]) for k in ORDER},
        fully_checked_wins=report["totals"]["fully_checked_wins"],
        cells=cells,
    )


def _arm(item):
    summary, worker = item["summary"], item["worker"]
    m = summary["metrics"]
    append = item["turns"]["append"]
    before = (worker["mixed_start_ns"] - append["send_ns"]) / 1e6
    after = (append["first_ns"] - worker["mixed_start_ns"]) / 1e6 - m["d_mixed_ms"]
    require(_close(m["append_ttft_ms"], before + m["d_mixed_ms"] + after), "Invalid mixed TTFT boundaries")
    require(
        (m[REST] is None and m[PEAK] is None and m["bg_append_max_gap_ms"] is None)
        or (m[REST] is not None and m[PEAK] is not None and _close(m[TPOT], m[REST] + m[PEAK])),
        "Invalid peak decomposition",
    )
    step = step_timing(item["turns"]["bg"], worker)
    cover = step["longest_covering_gap"]
    return dict(
        **{
            k: m[k]
            for k in (
                *CORE,
                "bg_pre_send_gap_ms",
                "bg_first32_gap_ms",
                "bg_append_decode_gap_ms",
                "bg_post_append_gap_ms",
            )
        },
        send_to_mix_ms=before,
        mix_end_to_first_ms=after,
        covering_gap_ms=cover["itl_ms"] if cover else None,
        arrival_during_mix=step["streams_with_arrival_during_forward"],
    )


def _waits(item):
    """Synchronous endpoint waits include waiting for the peer. Keep the endpoints separate."""
    summary = item["summary"]
    values = {}
    for side in ("d", "h"):
        trace = summary[f"{side}_broadcasts"]
        parts = {k: trace[k] for k in ("ids_ms", "d_to_h_kv_ms", "h_to_d_kv_ms", "last_hidden_ms")}
        total = summary["metrics"][f"{side}_exchange_ms"]
        require(abs(sum(parts.values()) - total) <= 0.001001, "Invalid endpoint waits")
        values[side] = dict(parts, total_ms=total)
    return values


def _delta(pair):
    left, right = pair
    a, b = (_arm(item) for item in pair)
    x, y = left["summary"], right["summary"]
    diff = {
        k: round(b[k] - a[k], 6) if a[k] is not None and b[k] is not None else None
        for k in a
        if k != "arrival_during_mix"
    }
    return dict(
        pair=x["pair"],
        trials=[x["index"], y["index"]],
        first="B1" if x["index"] < y["index"] else "L",
        input=x["g4c_stream"],
        delta_ms=diff,
        arrival_during_mix=[a["arrival_during_mix"], b["arrival_during_mix"]],
        l_wait_ms=_waits(right),
    )


def _strata(rows):
    groups = {}
    for first in ("B1", "L"):
        group = [r for r in rows if r["first"] == first]
        if not group:
            continue
        stats = {}
        for field in group[0]["delta_ms"]:
            values = [row["delta_ms"][field] for row in group]
            # A missing window is not a zero-length delay.
            stats[field] = None if None in values else round(mean(values), 6)
        groups[first] = dict(count=len(group), mean_delta_ms=stats)
    return groups


class Audit(g4c_verify.Audit):
    """Retain trial observations only for a fresh offline audit of the original G4C schedule."""

    def __init__(self, out):
        super().__init__(out)
        self.observations = defaultdict(lambda: defaultdict(list))

    def _complete_cell(self):
        a, b = self.observed
        for item, arm in zip((a, b), self.arms[-2:]):
            item["worker"] = arm["worker"]
        if a["summary"]["append_arm"] != "B1":
            a, b = b, a
        s = a["summary"]
        self.observations[s["cell"]][s["phase"]].append((a, b))
        super()._complete_cell()

    def diagnostics(self):
        report = self.finish()
        review = summarize(g4c_verify.compact(report))
        review["source"] = "run_directory"
        for i, cell in enumerate(review["cells"]):
            phases = self.observations[i]
            require(set(phases) == {"trace", "warmup", "timing"}, "Incomplete G4C phase coverage")
            timing = report["cells"][i]["timing"]
            valid = timing["valid"]
            rows = [_delta(pair) for pair in phases["timing"] if pair[0]["summary"]["pair"] in valid]
            require(
                [r["pair"] for r in rows] == valid and [r["delta_ms"][TPOT] for r in rows] == timing["tpot_deltas_ms"],
                "Timing reconstruction differs from original pairing",
            )
            cell["details"] = dict(
                events={k: events(v) for k, v in phases.items()},
                dropped=timing["dropped"],
                by_first=_strata(rows),
                valid_pairs=rows,
            )
        return review


def review(path):
    if path.is_dir():
        audit = Audit(path)
        for trial in audit.sequence:
            audit.add(trial)
        return audit.diagnostics()
    return summarize(json.loads(path.read_text()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="G4C summary.json or original run directory")
    args = parser.parse_args()
    try:
        report = review(args.source)
    except (OSError, ValueError, KeyError, TypeError, IndexError, AttributeError, OverflowError) as exc:
        parser.error(f"Cannot audit G4C evidence: {exc}")
    print(json.dumps(report, allow_nan=False, separators=(",", ":")))
