# SPDX-License-Identifier: Apache-2.0
"""Locate background delay in the original G5.31/32 request logs without exporting tokens."""

from __future__ import annotations

import json
import math
from statistics import mean

WIDTHS = dict(first12=12, pre16=16, peak=1, event_other15=15, next32=32, last16=16, remainder35=35)
SLOTS = ("native1", "native2", "pcp1", "pcp2")


class IncompleteWindow(ValueError):
    """A stream has no disjoint set of complete timing windows."""


def _check(ok, message):
    if not ok:
        raise ValueError(message)


def split_stream(row, send, first):
    """Partition all 127 gaps. The peak is the largest gap overlapping append TTFT."""
    chunks = row["chunks"]
    _check(row["ok"] is True and row["n_tokens"] == 128 and chunks, "Wrong background stream")
    _check(all(type(n) is int and n > 0 for _, n in chunks) and sum(n for _, n in chunks) == 128, "Wrong token count")
    if len(chunks) != 128:
        raise IncompleteWindow("Merged SSE chunks")
    times = [t for t, _ in chunks]
    _check(
        times[0] == row["first_ns"]
        and times[-1] == row["last_ns"]
        and all(type(t) is int for t in times)
        and times == sorted(times)
        and times[0] < send < first < times[-1],
        "Invalid background timestamps",
    )
    j = next(i for i in range(127) if times[i] <= send < times[i + 1])
    if j < 28 or j + 48 > 111 or first > times[j + 16]:
        raise IncompleteWindow("Overlapping or incomplete windows")
    gaps = [(b - a) / 1e6 for a, b in zip(times, times[1:])]
    peak = max((i for i in range(j, j + 16) if times[i] < first), key=gaps.__getitem__)
    parts = dict(
        first12=gaps[:12],
        pre16=gaps[j - 16 : j],
        peak=[gaps[peak]],
        event_other15=gaps[j:peak] + gaps[peak + 1 : j + 16],
        next32=gaps[j + 16 : j + 48],
        last16=gaps[-16:],
        remainder35=gaps[12 : j - 16] + gaps[j + 48 : -16],
    )
    _check(all(len(parts[k]) == n for k, n in WIDTHS.items()), "Unexpected interval count")
    return {k: mean(v) for k, v in parts.items()}


def _verify(values, timing):
    measured = {
        "bg_tpot_mean_ms": sum(values[k] * n for k, n in WIDTHS.items()) / 127,
        "bg_pre16_ms": values["pre16"],
        "bg_event16_ms": (values["peak"] + 15 * values["event_other15"]) / 16,
        "bg_peak_contribution_ms": values["peak"] / 127,
    }
    for k, v in measured.items():
        _check(math.isclose(v, timing[k], abs_tol=1e-8), f"Recomputed {k} differs from the source summary")


def _trial(root, case, slot):
    arm = case["arms"][slot]
    mode = "B1" if slot.startswith("native") else "C"
    folder = root / f"{arm['index']:03d}-d{case['owner']}-u{case['suffix']}-{mode}"
    with (folder / "requests.jsonl").open() as f:
        rows = [json.loads(line) for line in f if line.strip()]
    _check(
        all(x["ok"] is True and x["seed"] == case["seed"] and x["mode"] == mode for x in rows),
        f"Wrong trial in {folder.name}",
    )
    (req,) = [x for x in rows if x["turn"] == "append"]
    bg = [x for x in rows if x["turn"] == "bg"]
    _check(
        req["prompt_tokens"] == 8192 + case["suffix"]
        and sorted(x["index"] for x in bg) == list(range(case["background"])),
        f"Wrong inputs in {folder.name}",
    )
    streams = [split_stream(x, req["send_ns"], req["first_ns"]) for x in bg]
    values = {k: mean(s[k] for s in streams) for k in WIDTHS}
    _verify(values, arm["timing"])
    return values


def review(root, eligible_cases):
    rows, skipped = [], []
    for case in eligible_cases:
        identity = {k: case[k] for k in ("owner", "seed", "suffix", "background", "order")}
        try:
            trials = {s: _trial(root, case, s) for s in SLOTS}
        except IncompleteWindow as exc:
            skipped.append(dict(**identity, reason=str(exc)))
            continue
        pair = {arm: {k: mean(trials[f"{arm}{i}"][k] for i in (1, 2)) for k in WIDTHS} for arm in ("native", "pcp")}
        rows.append(dict(**identity, **pair))
    _check(rows, "No complete paired windows")
    cells = []
    for n, b in sorted({(r["suffix"], r["background"]) for r in rows}):
        selected = [r for r in rows if (r["suffix"], r["background"]) == (n, b)]
        delta = {k: mean(r["pcp"][k] - r["native"][k] for r in selected) for k in WIDTHS}
        contributions = {k: v * WIDTHS[k] / 127 for k, v in delta.items()}
        cells.append(
            dict(
                suffix=n,
                background=b,
                n=len(selected),
                interval_delta_ms=delta,
                tpot_contribution_ms=contributions,
                delta_tpot_ms=sum(contributions.values()),
            )
        )
    return dict(interval_counts=WIDTHS, scored=len(rows), excluded=skipped, cells=cells, cases=rows)
