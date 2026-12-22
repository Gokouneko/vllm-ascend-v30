# SPDX-License-Identifier: Apache-2.0
"""Paired G4J timing and trajectory checks on complete, verified deployments."""

from __future__ import annotations

from collections import Counter
from math import isfinite
from statistics import mean, median

import g4j_plan
import g22_metrics
from g1_verify import require
from g2_audit import compare_rows

DEPLOYMENTS = {"single": 1, "chunked": 2}
CORE = ("bg_tpot_mean_ms", "bg_append_max_gap_ms", "append_ttft_ms", "d_mixed_max_ms", "d_mixed_total_ms")
FIELDS = (*CORE, "bg_pre_send_gap_ms", "bg_first32_gap_ms")


def _sample(record):
    trial, turns, steps = (record[k] for k in ("trial", "turns", "steps"))
    bg = turns["bg"]
    n = trial["background"]
    require(
        len(steps) == trial["chunks"] and [r["index"] for r in bg] == list(range(n)),
        "Background order or mixed-step count changed",
    )
    positions = [list(step["positions"]) for step in steps]
    slots = [list(step["slots"]) for step in steps]
    require(
        all(all(type(i) is int for i in order) and sorted(order) == list(range(n)) for order in slots),
        "Invalid mixed runner row permutation",
    )
    times = [step["mixed_ms"] for step in steps]
    require(
        all(type(t) in (float, int) and isfinite(t) and t >= 0 for t in times)
        and all(len(pos) == n for pos in positions)
        and all(type(p) is int and 0 <= p < bg[i]["n_tokens"] for pos in positions for i, p in enumerate(pos))
        and all(x < y for a, b in zip(positions, positions[1:]) for x, y in zip(a, b)),
        "Invalid D time or mixed output positions",
    )
    # One send and one TTFT for both chunks. A merged SSE chunk keeps its endpoint TPOT but loses its token gap.
    timing = g22_metrics.summarize([turns["prime"], *bg, turns["append"], turns["reuse"]])
    require(timing["all_cover_append"], "Incomplete background coverage")
    timing.update(d_mixed_max_ms=max(times), d_mixed_total_ms=sum(times))
    metrics = {k: timing[k] for k in FIELDS}
    require(all(v is None or isfinite(v) for v in metrics.values()), "Invalid timing")
    return dict(
        trial=trial["index"],
        pair=trial["pair"],
        input=trial["g4c_stream"],
        mode=trial["mode"],
        phase=trial["phase"],
        steps_ms=times,
        positions=positions,
        slots=slots,
        before_send=[r["tokens_before_send"] for r in timing["background"]],
        metrics=metrics,
    )


def _index(records, chunks):
    """Bind every sample to one planned trial. Raw turns stay outside the serialized report."""
    loads = g4j_plan.backgrounds(chunks)
    spec = dict(g3=True, g4j=True, chunks=chunks, lengths=[g4j_plan.SUFFIX], backgrounds=loads, pairs=g4j_plan.PAIRS)
    schedule = g4j_plan.trials(spec)
    indexed = {r["trial"]["index"]: r for r in records}
    require(len(records) == len(indexed) == len(schedule), "Missing or duplicate G4J trials")
    groups = {n: [{} for _ in range(g4j_plan.PAIRS + 1)] for n in loads}
    for t in schedule:
        record = indexed.get(t["index"])
        require(
            record is not None
            and all(
                record["trial"][k] == t[k]
                for k in ("cell", "background", "pair", "mode", "chunks", "suffix", "g4c_stream", "phase")
            ),
            "G4J trial differs from its assigned group",
        )
        groups[t["background"]][t["pair"]][t["mode"]] = (_sample(record), record["turns"])
    return groups


def _events(left, right):
    changes = compare_rows(left[1], right[1])["mismatches"]
    targets, background = [], []
    for change in changes:
        output = change["field"] == "output_ids"
        first = change["position"]
        if change["turn"] != "bg":
            targets.append(dict(turn=change["turn"], field="output" if output else "input", first=first))
            continue
        require(output, "Mismatched background prompts")
        stream = change["index"]
        positions = [[step[stream] for step in arm[0]["positions"]] for arm in (left, right)]
        background.append(
            dict(
                stream=stream,
                first_output=first,
                positions=positions,
                slots=[[step[stream] for step in arm[0]["slots"]] for arm in (left, right)],
                before_send=[first < arm[0]["before_send"][stream] for arm in (left, right)],
                vs_steps=[
                    ["before" if first < p else "at" if first == p else "after" for p in pos] for pos in positions
                ],
            )
        )
    return targets, background


def _pair(left, right, cross):
    a, b = left[0], right[0]
    require((a["pair"], a["input"]) == (b["pair"], b["input"]), "Unpaired G4J input")
    targets, background = _events(left, right)
    # Across deployments the second step has no counterpart. Keep both raw position vectors in the samples.
    shifted = [[i for i, (p, q) in enumerate(zip(x, y)) if p != q] for x, y in zip(a["positions"], b["positions"])]
    shifted_slots = [[i for i, (p, q) in enumerate(zip(x, y)) if p != q] for x, y in zip(a["slots"], b["slots"])]
    delta = {}
    for field in FIELDS:
        x, y = a["metrics"][field], b["metrics"][field]
        delta[field] = y - x if x is not None and y is not None else None
    reasons = []
    if targets:
        reasons.append("target_changed")
    if background:
        reasons.append("background_changed")
    if any(shifted):
        reasons.append("different_position")
    if any(delta[k] is None for k in CORE):
        reasons.append("missing_timing")
    return dict(
        pair=a["pair"],
        input=a["input"],
        trials=[a["trial"], b["trial"]],
        first=None if cross else min((a, b), key=lambda r: r["trial"])["mode"],
        delta_ms=delta,
        excluded=reasons,
        shifted_by_step=shifted,
        shifted_slots_by_step=shifted_slots,
        target_changes=targets,
        background_changes=background,
    )


def _stats(rows):
    """Keep each metric's denominator visible. Never average over missing measurements."""
    summary = {}
    for field in FIELDS:
        values = [r["delta_ms"][field] for r in rows]
        valid = len(values) - values.count(None)
        complete = valid > 0 and valid == len(rows)
        summary[field] = dict(
            valid=valid,
            mean_ms=mean(values) if complete else None,
            median_ms=median(values) if complete else None,
            lower=sum(d < 0 for d in values) if complete else None,
        )
    return dict(
        pairs=len(rows),
        inputs=Counter(str(r["input"]) for r in rows),
        orders=Counter(r["first"] for r in rows if r["first"] is not None),
        metrics=summary,
    )


def _slot_review(rows, streams):
    """Compare runner rows without filtering on eventual output equality or changing timing eligibility."""
    counts = dict(streams=len(rows) * streams, shifted_position=0, changed_before_mix=0)
    for label in ("same_slots", "different_slots"):
        counts[label] = dict(streams=0, unchanged=0, at_or_between=0, after_last=0)
    for row in rows:
        moved = set().union(*row["shifted_by_step"])
        reordered = set().union(*row["shifted_slots_by_step"])
        changed = {event["stream"]: event for event in row["background_changes"]}
        counts["shifted_position"] += len(moved)
        for stream in range(streams):
            if stream in moved:
                continue
            event = changed.get(stream)
            # All step positions agree for this stream, so either side supplies the same boundaries.
            if event and event["first_output"] < event["positions"][0][0]:
                counts["changed_before_mix"] += 1
                continue
            group = counts["different_slots" if stream in reordered else "same_slots"]
            group["streams"] += 1
            if not event:
                group["unchanged"] += 1
            elif event["first_output"] > event["positions"][0][-1]:
                group["after_last"] += 1
            else:
                group["at_or_between"] += 1
    return counts


def _contrast(pairs, *, streams, cross=False):
    warmup, *rows = [_pair(a, b, cross) for a, b in pairs]
    matched = [r for r in rows if not r["excluded"]]
    # A changed append output can also change the reuse prompt. Report these separately.
    targets = Counter(event["field"] for r in rows for event in r["target_changes"])
    return dict(
        observational=cross,
        warmup=warmup,
        rows=rows,
        all=_stats(rows),
        matched=None if cross else _stats(matched),
        first_step_matched=_stats(matched) if cross else None,
        exclusions=Counter(reason for r in rows for reason in r["excluded"]),
        target_changes=sum(targets.values()),
        target_input_changes=targets["input"],
        target_output_changes=targets["output"],
        background_changes=sum(len(r["background_changes"]) for r in rows),
        slot_review=None if cross else _slot_review(rows, streams),
        review=bool(warmup["excluded"] or len(matched) != len(rows)),
    )


def summarize(deployments):
    """Compare C minus B1 within each load, then chunked minus single for each heavy-load path."""
    require(deployments and set(deployments) <= DEPLOYMENTS.keys(), "Unknown or empty G4J deployment")
    cells, comparisons, heavy = [], {}, {}
    for name, chunks in DEPLOYMENTS.items():
        if name not in deployments:
            continue
        for cell, (n, groups) in enumerate(_index(deployments[name], chunks).items()):
            samples = [sample for group in groups for sample, _ in group.values()]
            cells.append(
                dict(deployment=name, cell=cell, background=n, chunks=chunks, suffix=g4j_plan.SUFFIX, samples=samples)
            )
            comparisons[f"{name}_{n}_B1_vs_C"] = _contrast(((g["B1"], g["C"]) for g in groups), streams=n)
            if n == 16:
                heavy[name] = groups
    if len(heavy) == 2:
        for mode in ("B1", "C"):
            pairs = ((a[mode], b[mode]) for a, b in zip(heavy["single"], heavy["chunked"]))
            comparisons[f"{mode}_16_single_vs_chunked"] = _contrast(pairs, streams=16, cross=True)
    return dict(review=any(c["review"] for c in comparisons.values()), cells=cells, comparisons=comparisons)
