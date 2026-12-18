# SPDX-License-Identifier: Apache-2.0
"""Compare the frozen G4C path against its original, uninstrumented B1 pairs."""

from __future__ import annotations

from collections import Counter
from math import isfinite
from statistics import median

import g4_metrics
from g1_verify import require
from g4_runtime import policy
from g4b_summary import _branches
from g4c_plan import PAIRS, STREAMS
from g4r_positions import position_review

DIAGNOSTICS = ("d_exchange_ms", "h_forward_ms", "h_exchange_ms")


def _check_pairs(pairs):
    require(
        sorted(a["summary"]["pair"] for a, _ in pairs) == list(range(1, PAIRS + 1))
        and len({a["summary"]["cell"] for a, _ in pairs}) == 1,
        "Expected each G4C timing pair once",
    )
    counts = Counter()
    for left, right in pairs:
        a, b = left["summary"], right["summary"]
        require(
            a["phase"] == b["phase"] == "timing"
            and (a["append_arm"], b["append_arm"]) == ("B1", "L")
            and (a["g4_label"], b["g4_label"]) == ("B1", "OM")
            and a["g4c_stream"] == b["g4c_stream"] in STREAMS
            and a["index"] != b["index"]
            and left["trace"]["order"]
            and right["trace"]["order"],
            "Expected matched G4C timing trials with recorded runner order",
        )
        counts[a["g4c_stream"], a["index"] < b["index"]] += 1
        for trial in (a, b):
            values = (trial["metrics"].get(k) for k in (*g4_metrics.FIELDS, *DIAGNOSTICS))
            require(all(v is None or isfinite(v) for v in values), "Nonfinite G4C timing")
    require(
        all(counts[stream, first] == 2 for stream in STREAMS for first in (True, False)),
        "Unbalanced G4C timing schedule",
    )


def _outcome(unsafe, streams, by_order, stream_centers):
    if unsafe:
        return "accuracy_review"
    if any(min(group["order_counts"]) == 0 for group in streams.values()):
        return "insufficient_pairs"
    # Both inputs cover both orders, so each order has at least two distinct pairs.
    centers = [*by_order[policy.TPOT], *stream_centers]
    if min(centers) > 0:
        return "tpot_regression"
    if any(max(by_order[field]) >= 0 for field in policy.BENEFITS):
        return "mixed_step_uncertain"
    return "lower_in_both_orders" if max(centers) < 0 else "tpot_uncertain"


def timing(pairs):
    """Report L minus B1. Counts are [B1 first, L first], metric rows follow G4 COLUMNS."""
    _check_pairs(pairs)
    summary, by_order = g4_metrics.timing(pairs)
    valid = [(a["summary"], b["summary"]) for a, b in pairs if a["summary"]["pair"] in summary["valid"]]
    streams, centers = {}, []
    for stream in STREAMS:
        group = [(a, b) for a, b in valid if a["g4c_stream"] == stream]
        values = [(a["metrics"][policy.TPOT], b["metrics"][policy.TPOT], a["index"] < b["index"]) for a, b in group]
        row, _ = g4_metrics._stat(values)
        first = sum(v[2] for v in values)
        streams[str(stream)] = dict(
            valid=[a["pair"] for a, _ in group], order_counts=[first, len(group) - first], tpot_ms=row
        )
        if values:
            centers.append(median(y - x for x, y, _ in values))

    diagnostics = {}
    for key in DIAGNOSTICS:
        samples = [b["metrics"].get(key) for _, b in valid]
        if samples and None not in samples:
            diagnostics[key] = g4_metrics._display(median(samples))

    # Timing has real positions, but no KV history or hidden-state fingerprints.
    review = position_review(pairs)
    branches = _branches(review["details"])
    branches.pop("alignment", None)
    branches.update(positions=review["positions"], changed_by_position=review["changed_by_position"])
    unsafe = g4_metrics._unsafe(summary["dropped"])
    first = len(summary["b1_first"])
    summary.update(
        outcome=_outcome(unsafe, streams, by_order, centers),
        unsafe=unsafe,
        order_counts=[first, len(valid) - first],
        by_stream=streams,
        candidate_medians=diagnostics,
        branches=branches,
    )
    return summary
