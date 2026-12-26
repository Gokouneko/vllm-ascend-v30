# SPDX-License-Identifier: Apache-2.0
"""Split one verified G5.27 append into disjoint client-visible timing contributions."""

from __future__ import annotations

from math import isclose, isfinite

import review_g528
from g1_verify import require
from g2_metrics import _stream
from g515_verify import CLOCKS
from g516_verify import ttft_phases
from g516_window import WIDTH

TTFT = (
    "send_to_worker_ms",
    "worker_to_mixed_ms",
    "mixed_to_logits_ms",
    "between_steps_ms",
    "logits_to_first_ms",
    *CLOCKS,
    "mixed_other_ms",
)
TPOT = ("pre_mixed_tpot_ms", "mixed_tpot_ms", "post16_tpot_ms", "tail_tpot_ms")
INTERVALS = 127


def _ttft(turns, workers, arm):
    timing = arm["timing"]
    require(len(workers) in (1, 2) and arm["width"] in (1, 4), "Expected a G5.27 deployment")
    info, _ = _stream(turns["append"])
    phases = [ttft_phases(worker, turns) for worker in workers]
    # The end of step 1 to receipt of the first append token includes the entirety
    # of step 2. Only count the outer endpoints of the request once.
    between = 0
    for previous, current in zip(workers, workers[1:]):
        elapsed = current["g516"]["worker_entry_ns"] - previous["g516"]["logits_ready_ns"]
        require(elapsed >= 0, "Overlapping G5.27 worker clocks")
        between += elapsed
    values = dict(
        send_to_worker_ms=phases[0]["append_to_worker_ms"],
        worker_to_mixed_ms=sum(p["worker_to_mixed_ms"] for p in phases),
        mixed_to_logits_ms=sum(p["mixed_to_logits_ms"] for p in phases),
        between_steps_ms=between / 1e6,
        logits_to_first_ms=phases[-1]["logits_to_first_ms"],
        **dict.fromkeys(CLOCKS, 0.0),
        mixed_other_ms=0.0,
    )
    for worker in workers:
        exchange = worker["exchange_ms"]
        require(worker["width"] == arm["width"] and 0 <= exchange <= worker["mixed_ms"], "Invalid mixed exchange")
        if arm["width"] == 1:
            require(exchange == 0 and "g515" not in worker, "Unexpected native exchange")
        else:
            receipt = worker["g515"]
            require(
                all(isfinite(receipt[k]) and receipt[k] >= 0 for k in CLOCKS)
                and isclose(sum(receipt[k] for k in CLOCKS), exchange, abs_tol=1e-6),
                "Inconsistent exchange clocks",
            )
            for key in CLOCKS:
                values[key] += receipt[key]
        # This residual also includes pre-collective fences and host work.
        values["mixed_other_ms"] += worker["mixed_ms"] - exchange
    require(
        all(isclose(sum(w[k] for w in workers), timing[k], abs_tol=1e-6) for k in ("mixed_ms", "exchange_ms"))
        and isclose(values["kv_exchange_ms"], timing["kv_exchange_ms"], abs_tol=1e-6)
        and isclose(sum(values.values()), info["ttft_ms"], abs_tol=1e-6)
        and isclose(info["ttft_ms"], timing["append_ttft_ms"], abs_tol=1e-6),
        "G5.29 phases disagree with G5.27 append timings",
    )
    return values


def _tpot(turns, workers, timing, gap):
    missing = dict.fromkeys(TPOT)
    pre = timing["bg_pre16_ms"]
    if gap is None or pre is None or gap["after"] != gap["streams"]:
        return missing
    streams = turns["bg"]
    require(len(streams) == gap["streams"] > 0 and isclose(gap["pre_ms"], pre, abs_tol=1e-9), "Mismatched gap inputs")
    for row in streams:
        info, _ = _stream(row)
        if info["merged_chunks"]:
            return missing
        require(info["n_tokens"] == INTERVALS + 1, "Expected 127 background intervals")
    starts = review_g528._starts(turns, workers)
    totals = dict.fromkeys(TPOT, 0.0)
    for row, choices in zip(streams, starts):
        if len(choices) != 1:
            return missing
        # The interval generating output token p begins at token p-1.
        begin = next(iter(choices)) - 1
        end = begin + len(workers)
        if end + WIDTH > INTERVALS:
            return missing
        bounds = (0, begin, end, end + WIDTH, INTERVALS)
        times = row["chunks"]
        for key, a, b in zip(TPOT, bounds, bounds[1:]):
            totals[key] += (times[b][0] - times[a][0]) / 1e6 - (b - a) * pre
    values = {key: total / (len(streams) * INTERVALS) for key, total in totals.items()}
    require(
        all(isclose(values["mixed_tpot_ms"] * INTERVALS, gap[k], abs_tol=1e-8) for k in ("low_ms", "high_ms"))
        and isclose(sum(values.values()), timing["full_adjusted_tpot_ms"], abs_tol=1e-8),
        "G5.29 intervals disagree with the G5.28 mixed gap or G5.27 adjusted TPOT",
    )
    return values


def measure(turns, workers, arm, gap):
    """Return TTFT in ms and contributions to full adjusted TPOT in ms per token."""
    return {**_ttft(turns, workers, arm), **_tpot(turns, workers, arm["timing"], gap)}
