# SPDX-License-Identifier: Apache-2.0
"""Describe background trajectories in verified G4F and G4G trials without changing timing pairs."""

from __future__ import annotations

from statistics import median

from g1_verify import require

ARMS = ("B1", "R", "E")
MAX_EXAMPLES = 3


def _position(item, stream):
    return item["mixed"][stream]["mixed_positions"][0]


def _control(groups, left, candidate, stream):
    """Look for E's complete output in another native run at this position, without inferring KV equality."""
    row = candidate["turns"]["bg"][stream]
    status = "no_other_native"
    for group in groups:
        for label in ("B1", "R"):
            native = group[label]
            other = native["turns"]["bg"][stream]
            if (
                native is left
                or native["summary"]["g4c_stream"] != candidate["summary"]["g4c_stream"]
                or other["prompt_sha256"] != row["prompt_sha256"]
                or native["turns"]["append"]["prompt_sha256"] != candidate["turns"]["append"]["prompt_sha256"]
                or _position(native, stream) != _position(candidate, stream)
            ):
                continue
            if other["output_ids"] == row["output_ids"]:
                return "seen"
            status = "not_seen"
    return status


def _contrast(groups, a, b):
    counts = dict(
        pairs=len(groups),
        streams=0,
        pairs_different_position=0,
        different_position=0,
        pairs_changed=0,
        changed=0,
        before_both=0,
        after_both=0,
        at_or_between=0,
        same_position_late=0,
        examples=[],
    )
    if b == "E":
        counts["e_native_controls"] = dict(seen=0, not_seen=0, no_other_native=0)
    for group in groups:
        left, right = group[a], group[b]
        moved = changed = False
        for stream, (x, y) in enumerate(zip(left["turns"]["bg"], right["turns"]["bg"])):
            p, q = _position(left, stream), _position(right, stream)
            counts["streams"] += 1
            if p != q:
                moved = True
                counts["different_position"] += 1
            if x["output_ids"] == y["output_ids"]:
                continue
            changed = True
            counts["changed"] += 1
            require(len(x["output_ids"]) == len(y["output_ids"]), "Different background output lengths")
            first = next(i for i, (u, v) in enumerate(zip(x["output_ids"], y["output_ids"])) if u != v)
            if first < min(p, q):
                counts["before_both"] += 1
            elif first > max(p, q):
                counts["after_both"] += 1
            else:
                counts["at_or_between"] += 1
            if p == q and first > p:
                counts["same_position_late"] += 1
                summary = left["summary"]
                event = dict(
                    pair=summary["pair"], input=summary["g4c_stream"], stream=stream, position=p, first_output=first
                )
                if b == "E":
                    status = _control(groups, left, right, stream)
                    counts["e_native_controls"][status] += 1
                    event["e_native_control"] = status
                if len(counts["examples"]) < MAX_EXAMPLES:
                    counts["examples"].append(event)
        counts["pairs_different_position"] += moved
        counts["pairs_changed"] += changed
    return counts


def _arrival(items):
    # Client receipt times can include buffering. Use the audited runner positions for comparisons.
    spreads, ranges = [], []
    for item in items:
        first = [row["first_ns"] for row in item["turns"]["bg"]]
        positions = [_position(item, i) for i in range(len(first))]
        spreads.append((max(first) - min(first)) / 1e6)
        ranges.append((min(positions), max(positions)))
    return dict(
        first_token_spread_median_ms=median(spreads),
        first_token_spread_max_ms=max(spreads),
        mixed_position_range=[min(lo for lo, _ in ranges), max(hi for _, hi in ranges)],
        max_position_spread=max(hi - lo for lo, hi in ranges),
    )


def compare(groups):
    """Compare the assigned B1/R/E runs within one cell. Counts without a pairs prefix refer to streams."""
    timed = groups[1:]
    require(timed, "Missing timing groups")
    trials = set()
    reference = timed[0]["B1"]["summary"]
    n = reference["background"]
    for pair, group in enumerate(timed, 1):
        for label in ARMS:
            item = group[label]
            t = item["summary"]
            require(
                t["phase"] == "timing"
                and t["pair"] == pair
                and t["g4f_arm"] == label
                and t["index"] not in trials
                and t["g4c_stream"] == group["B1"]["summary"]["g4c_stream"]
                and all(t[k] == reference[k] for k in ("cell", "suffix", "background"))
                and len(item["turns"]["bg"]) == len(item["mixed"]) == n
                and all(not row["ambiguous"] and len(row["mixed_positions"]) == 1 for row in item["mixed"]),
                "Unpaired trials or ambiguous background positions",
            )
            trials.add(t["index"])
    result = {f"{a}_vs_{b}": _contrast(timed, a, b) for a, b in (("B1", "R"), ("B1", "E"), ("R", "E"))}
    result["arrival"] = {label: _arrival(g[label] for g in timed) for label in ARMS}
    return result
