# SPDX-License-Identifier: Apache-2.0
"""Account for all 127 background gaps in fixed token windows for each assigned triple."""

from __future__ import annotations

from statistics import mean, median

from g1_verify import require
from g4g_plan import ARMS
from review_g4c import TPOT

# One-based endpoint token numbers. Each gap belongs to exactly one window.
EDGES = (1, 32, 40, 72, 128)
COUNTS = tuple(b - a for a, b in zip(EDGES, EDGES[1:]))


def _window(item):
    """Return contributions to whole-stream TPOT. Do not infer arrivals inside a merged SSE chunk."""
    turns = item["turns"]
    send, first = turns["append"]["send_ns"], turns["append"]["first_ns"]
    parts = []
    peaks = 0
    for row in turns["bg"]:
        chunks = row["chunks"]
        if any(n != 1 for _, n in chunks):
            return None
        times = [ns for ns, _ in chunks]
        require(len(times) == EDGES[-1] and times[31] < send, "Expected 32 tokens before append injection")
        endpoints = [times[k - 1] for k in EDGES]
        parts.append([(b - a) / 127e6 for a, b in zip(endpoints, endpoints[1:])])
        # As in g2_metrics, consider complete gaps intersecting the TTFT interval and break ties by first arrival.
        starts = [i for i, (a, b) in enumerate(zip(times, times[1:])) if a < first and b > send and b > a]
        require(starts, "Missing append overlap")
        start = max(starts, key=lambda i: times[i + 1] - times[i])
        peaks += int(31 <= start < 39)
    values = [mean(column) for column in zip(*parts)]
    actual = item["measurement"]["metrics"][TPOT]
    require(abs(sum(values) - actual) < 1e-7, "Window contributions do not recover TPOT")
    return dict(parts=values, peaks=peaks, streams=len(parts))


def _stats(rows):
    if not rows:
        return dict(groups=0)
    d = [r["delta"] for r in rows]
    out = dict(
        groups=len(rows),
        mean_tpot_ms=round(mean(d), 6),
        median_tpot_ms=round(median(d), 6),
        lower=sum(x < 0 for x in d),
        mean_contribution_ms=None,
        mean_gap_delta_ms=None,
    )
    if all(r["parts"] is not None for r in rows):
        values = [mean(v) for v in zip(*(r["parts"] for r in rows))]
        require(abs(sum(values) - mean(d)) < 1e-7, "Delta contributions do not recover TPOT")
        out.update(
            mean_contribution_ms=[round(v, 6) for v in values],
            mean_gap_delta_ms=[round(v * 127 / n, 6) for v, n in zip(values, COUNTS)],
        )
    return out


def _adjusted(rows):
    """Subtract eight pre-injection gaps from the observed 32→40 elapsed time in each group."""
    deltas = []
    for row in rows:
        parts = row["parts"]
        # Contributions are elapsed times divided by 127. Round to ns before counting wins to avoid floating noise.
        value = None if parts is None else round(127 * (parts[1] - parts[0] * COUNTS[1] / COUNTS[0]), 6)
        deltas.append(value)
    valid = len(deltas) - deltas.count(None)
    complete = valid > 0 and valid == len(deltas)
    return dict(
        pairs=[r["pair"] for r in rows],
        deltas_ms=deltas,
        valid=valid,
        lower=sum(v < 0 for v in deltas) if complete else None,
        mean_ms=round(mean(deltas), 6) if complete else None,
        median_ms=round(median(deltas), 6) if complete else None,
    )


def _contrast(rows, *, adjusted, slots):
    """Use the same assignments for every time window. A matched subset may have unbalanced order."""

    def stats(subset):
        result = _stats(subset)
        if adjusted:
            result["adjusted_8gap"] = _adjusted(subset)
        return result

    result = dict(
        all=stats(rows),
        matched=stats([r for r in rows if r["matched"]]),
        by_input={str(k): stats([r for r in rows if r["input"] == k]) for k in (1, 2)},
        by_half=[stats(rows[: len(rows) // 2]), stats(rows[len(rows) // 2 :])],
    )
    if slots:
        result["by_e_slot"] = [stats([r for r in rows if r["e_slot"] == j]) for j in range(slots)]
    return result


def windows(groups, contrasts, *, candidate="E", adjusted=False):
    """Compare a single candidate with B1 and R. G4H uses its actual slot among all four assignments."""
    require(candidate in ("E", "A"), "Unknown timing candidate")
    arms = ("B1", "R", candidate)
    slots = (*ARMS, "A") if adjusted else arms
    measured = groups[1:]
    records = []
    coverage = {a: dict(peaks_within_32_40=0, streams=0, missing_groups=[]) for a in arms}
    for pair, group in enumerate(measured, 1):
        parts = {}
        for label in arms:
            sample = _window(group[label])
            if sample is None:
                coverage[label]["missing_groups"].append(pair)
                parts[label] = None
            else:
                coverage[label]["peaks_within_32_40"] += sample["peaks"]
                coverage[label]["streams"] += sample["streams"]
                parts[label] = sample["parts"]
        records.append(parts)

    out = dict(token_edges=list(EDGES), coverage=coverage)
    for a, b in (("B1", "R"), ("B1", candidate), ("R", candidate), ("native_mean", candidate)):
        name = f"{a}_vs_{b}"
        left = [a] if a != "native_mean" else ["B1", "R"]
        checks = [f"{label}_vs_{b}" for label in left]
        if len(left) == 2:
            checks.append("B1_vs_R")
        rows = []
        for i, (group, parts) in enumerate(zip(measured, records)):
            tpot = {label: group[label]["measurement"]["metrics"][TPOT] for label in arms}
            delta = tpot[b] - mean(tpot[label] for label in left)
            values = None
            if all(parts[label] is not None for label in [*left, b]):
                values = [v - mean(parts[label][j] for label in left) for j, v in enumerate(parts[b])]
            order = sorted(slots, key=lambda label: group[label]["summary"]["index"])
            rows.append(
                dict(
                    pair=i + 1,
                    input=group[b]["summary"]["g4c_stream"],
                    e_slot=order.index(candidate),
                    matched=all(contrasts[key]["rows"][i]["excluded"] is None for key in checks),
                    delta=delta,
                    parts=values,
                )
            )
        out[name] = _contrast(rows, adjusted=adjusted, slots=len(slots) if a == "native_mean" else 0)
    return out
