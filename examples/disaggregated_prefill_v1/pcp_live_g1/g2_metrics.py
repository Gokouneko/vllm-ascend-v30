# SPDX-License-Identifier: Apache-2.0
"""Client-visible delays for one mixed append. All timestamps are local monotonic nanoseconds."""

from __future__ import annotations

from math import ceil
from statistics import mean

from g1_verify import require


def _p95(values):
    # Nearest rank, over requests. A tiny group therefore reports its maximum.
    return sorted(values)[ceil(0.95 * len(values)) - 1]


def _stream(row):
    chunks = row["chunks"]
    n = row["n_tokens"]
    send, first, last, done = (row[k] for k in ("send_ns", "first_ns", "last_ns", "done_ns"))
    require(row["ok"] is True and type(n) is int and n > 1, "Missing or failed G2 stream")
    require(
        all(type(t) is int for t in (send, first, last, done)) and 0 <= send <= first <= last <= done,
        "Invalid send/first/last/done ordering",
    )
    require(
        chunks and all(type(t) is int and type(count) is int and count > 0 for t, count in chunks),
        "Expected nonempty, timestamped SSE token chunks",
    )
    times = [t for t, _ in chunks]
    intervals = list(zip(times, times[1:]))
    require(
        first == times[0]
        and last == times[-1]
        and all(a <= b for a, b in intervals)
        and sum(k for _, k in chunks) == n,
        "Inconsistent token count or chunk timestamps",
    )
    merged = sum(k > 1 for _, k in chunks)
    gaps = [(b - a) / 1e6 for a, b in intervals]
    # TPOT uses observable endpoints; the older bench.py convention includes SSE teardown.
    # Never split a merged chunk into synthetic, equally spaced token arrivals.
    return dict(
        n_tokens=n,
        chunks=len(chunks),
        merged_chunks=merged,
        ttft_ms=(first - send) / 1e6,
        tpot_ms=(last - first) / 1e6 / (n - 1) if gaps else None,
        tpot_done_ms=(done - first) / 1e6 / (n - 1),
        first_gap_ms=gaps[0] if not merged else None,
        max_gap_ms=max(gaps) if not merged else None,
        max_chunk_gap_ms=max(gaps, default=None),
    ), intervals


def _background(row, send, first):
    info, intervals = _stream(row)
    at_send = row["first_ns"] < send < row["last_ns"]
    covered = at_send and send < first < row["last_ns"]
    info.update(
        index=row["index"],
        request_id=row["request_id"],
        covers_send=at_send,
        covers_append=covered,
        tokens_before_send=sum(n for t, n in row["chunks"] if t < send),
        send_chunk_gap_ms=None,
        send_gap_ms=None,
        append_max_chunk_gap_ms=None,
        append_max_gap_ms=None,
        peak_start_from_send_ms=None,
        peak_end_from_send_ms=None,
    )
    if at_send:
        a, b = next((a, b) for a, b in intervals if a <= send < b)
        info["send_chunk_gap_ms"] = (b - a) / 1e6
        if not info["merged_chunks"]:
            info["send_gap_ms"] = info["send_chunk_gap_ms"]
    if covered:
        # Keep the full wait even when it straddles either endpoint of the TTFT window.
        candidates = ((a, b) for a, b in intervals if a < first and b > send and b > a)
        a, b = max(candidates, key=lambda pair: pair[1] - pair[0])
        info.update(
            append_max_chunk_gap_ms=(b - a) / 1e6,
            peak_start_from_send_ms=(a - send) / 1e6,
            peak_end_from_send_ms=(b - send) / 1e6,
        )
        if not info["merged_chunks"]:
            info["append_max_gap_ms"] = info["append_max_chunk_gap_ms"]
    return info


def _index(rows):
    targets = [r for r in rows if r["turn"] == "append"]
    require(len(targets) == 1, "Expected one mixed append")
    bg = [r for r in rows if r["turn"] == "bg"]
    require(bg and all(type(r["index"]) is int and r["index"] >= 0 for r in bg), "Missing background or invalid index")
    indexed = {r["index"]: r for r in bg}
    require(len(indexed) == len(bg), "Duplicate background index")
    return targets[0], indexed


def summarize(rows):
    """Measure a single event. Client overlap alone cannot prove scheduler co-batching."""
    target, indexed = _index(rows)
    app, _ = _stream(target)
    bg = [_background(indexed[i], target["send_ns"], target["first_ns"]) for i in sorted(indexed)]

    def aggregate(field, reducer=max):
        values = [r[field] for r in bg]
        return reducer(values) if None not in values else None

    return dict(
        all_cover_append=all(r["covers_append"] for r in bg),
        all_cover_send=all(r["covers_send"] for r in bg),
        all_single_token_chunks=not app["merged_chunks"] and not any(r["merged_chunks"] for r in bg),
        bg_count=len(bg),
        bg_tpot_mean_ms=aggregate("tpot_ms", mean),
        bg_tpot_p95_ms=aggregate("tpot_ms", _p95),
        bg_tpot_done_mean_ms=aggregate("tpot_done_ms", mean),
        bg_max_gap_ms=aggregate("max_gap_ms"),
        bg_max_chunk_gap_ms=aggregate("max_chunk_gap_ms"),
        bg_append_max_gap_ms=aggregate("append_max_gap_ms"),
        bg_append_max_chunk_gap_ms=aggregate("append_max_chunk_gap_ms"),
        background=bg,
        **{f"append_{key}": value for key, value in app.items()},
    )


def compare(b1_rows, c_rows):
    """Pair the same streams by index, never by completion order. Deltas are C minus B1."""
    b1, c = summarize(b1_rows), summarize(c_rows)
    target, left = _index(b1_rows)
    other, right = _index(c_rows)
    errors = []
    if not b1["all_cover_append"] or not c["all_cover_append"]:
        errors.append("background does not bracket the full append TTFT window")
    if left.keys() != right.keys():
        errors.append("unpaired background indices")

    def matched(a, b):
        return a["prompt_sha256"] == b["prompt_sha256"] and a["n_tokens"] == b["n_tokens"]

    if not matched(target, other):
        errors.append("append prompt or output length differs")
    for i in sorted(left.keys() & right.keys()):
        if not matched(left[i], right[i]):
            errors.append(f"background {i} prompt or output length differs")

    def delta(a, b):
        return {k: b[k] - v if v is not None and b[k] is not None else None for k, v in a.items() if k.endswith("_ms")}

    pairs = []
    if not errors:
        for a, b in zip(b1["background"], c["background"]):
            pairs.append(
                dict(
                    index=a["index"], b1_request_id=a["request_id"], c_request_id=b["request_id"], delta_ms=delta(a, b)
                )
            )
    return dict(
        valid=not errors,
        errors=errors,
        all_single_token_chunks=b1["all_single_token_chunks"] and c["all_single_token_chunks"],
        delta_ms=delta(b1, c) if not errors else None,
        pairs=pairs,
    )
