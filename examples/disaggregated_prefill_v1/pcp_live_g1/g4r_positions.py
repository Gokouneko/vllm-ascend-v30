# SPDX-License-Identifier: Apache-2.0
"""Locate output differences independently of the original G4R exclusion priority."""

from __future__ import annotations

from collections import Counter

from g1_verify import require
from g2_audit import compare_rows
from g3_accuracy import compare_stream
from g4_plan import R_STAGES
from g4r_tail import compare_tail
from g32_plan import FOCUS
from review_g3 import _relation


def _position(row):
    opts = row["mixed_positions"]
    return opts[0] if len(opts) == 1 else None


def _alignment(rows):
    left, right = map(_position, rows)
    if left is None or right is None:
        return "ambiguous"
    return "same" if left == right else "different"


def _event(pair, stream, first):
    rows = [r["mixed"][stream] for r in pair]
    result = dict(
        stream=stream,
        first_output=first,
        before_send=[m["before_send"] for m in rows],
        mixed_positions=[m["mixed_positions"] for m in rows],
        slots=[m["slots"] for m in rows],
        alignment=_alignment(rows),
        received_before_send=[first < m["before_send"] for m in rows],
        vs_mixed=[_relation(first, m) for m in rows],
    )
    # Timing trials retain token positions, but no history or mixed-state fingerprints.
    if pair[0]["summary"]["phase"] == "trace":
        diff = compare_stream(*pair, R_STAGES, stream, check_repeat=False)
        result["trace_exclusion"] = diff["excluded"]
    return result


def _focus(pair, first, classes):
    # Class numbers are local to one phase and shape. Never export prompt or generated tokens.
    trajectories = []
    for entry in pair:
        bg = entry["turns"]["bg"][FOCUS]
        key = (bg["prompt_sha256"], entry["turns"]["append"]["prompt_sha256"], bg["output_sha256"])
        trajectories.append(classes.setdefault(key, len(classes)))
    result = dict(
        first_output=first,
        trajectories=trajectories,
        mixed_positions=[_position(r["mixed"][FOCUS]) for r in pair],
    )
    if pair[0]["summary"]["phase"] == "trace":
        result["common_tail"] = compare_tail(*pair, first)
    return result


def position_review(pairs):
    """Describe original pairs in native-first order without modifying eligibility or timing."""
    routes, positions, changes, classes = Counter(), Counter(), Counter(), {}
    details = []
    for pair in pairs:
        a, b = pair
        x, y = a["summary"], b["summary"]
        require(
            x["mode"] == "B1"
            and x["pair"] == y["pair"]
            and x["phase"] == y["phase"]
            and x["cell"] == y["cell"]
            and len(a["mixed"]) == len(b["mixed"]),
            "Unexpected G4R comparison",
        )
        route = f"{x['g4_label']}-{y.get('append_arm', y['g4_label'])}"
        routes[route] += 1
        counts = Counter(_alignment(rows) for rows in zip(a["mixed"], b["mixed"]))
        positions.update(counts)
        mismatches = compare_rows(a["turns"], b["turns"])["mismatches"]
        diffs = {d["index"]: d["position"] for d in mismatches if d["turn"] == "bg" and d["field"] == "output_ids"}
        events = [_event(pair, stream, first) for stream, first in diffs.items()]
        changes.update(e["alignment"] for e in events)
        detail = dict(
            pair=x["pair"],
            trials=[x["index"], y["index"]],
            route=route,
            positions=counts,
            background=events,
            target_changed=any(d["turn"] != "bg" for d in mismatches),
        )
        if len(a["mixed"]) > FOCUS:
            detail["focus"] = _focus(pair, diffs.get(FOCUS), classes)
        details.append(detail)
    return dict(routes=routes, positions=positions, changed_by_position=changes, details=details)
