# SPDX-License-Identifier: Apache-2.0
"""Compare each G4H candidate against two agreeing native background trajectories."""

from __future__ import annotations

import g4g_events
from g1_verify import require


def _agreed(timed, label):
    """Count each stream once per candidate. The two candidates may share the same divergence."""
    counts = dict(
        eligible=0,
        changed=0,
        aligned=dict(eligible=0, before_all=0, at_or_between=0, after_all=0),
        shifted=dict(eligible=0, before_all=0, at_or_between=0, after_all=0),
        native_controls=dict(seen=0, not_seen=0, no_other_native=0),
        examples=[],
    )
    for group in timed:
        base, repeat, candidate = group["B1"], group["R"], group[label]
        for stream, row in enumerate(base["turns"]["bg"]):
            ref = row["output_ids"]
            if ref != repeat["turns"]["bg"][stream]["output_ids"]:
                continue
            counts["eligible"] += 1
            positions = [g4g_events._position(item, stream) for item in (base, repeat, candidate)]
            low, high = min(positions), max(positions)
            bucket = counts["aligned" if low == high else "shifted"]
            bucket["eligible"] += 1
            ids = candidate["turns"]["bg"][stream]["output_ids"]
            if ids == ref:
                continue
            counts["changed"] += 1
            require(len(ref) == len(ids), "Different background output lengths")
            first = next(i for i, (x, y) in enumerate(zip(ref, ids)) if x != y)
            bucket["before_all" if first < low else "after_all" if first > high else "at_or_between"] += 1
            if first <= high or low != high:
                continue
            # Both current native trajectories already disagree with the candidate. Look only in other groups.
            status = g4g_events._control((other for other in timed if other is not group), base, candidate, stream)
            counts["native_controls"][status] += 1
            if len(counts["examples"]) < g4g_events.MAX_EXAMPLES:
                t = candidate["summary"]
                counts["examples"].append(
                    dict(
                        pair=t["pair"],
                        input=t["g4c_stream"],
                        stream=stream,
                        position=low,
                        first_output=first,
                        native_control=status,
                    )
                )
    counts["same_position_late"] = counts["aligned"]["after_all"]
    return counts


def compare(groups):
    """Extend the existing B1/R/E diagnostics with the assigned A run without changing timing eligibility."""
    result = g4g_events.compare(groups)
    timed = groups[1:]
    seen = {group[label]["summary"]["index"] for group in timed for label in g4g_events.ARMS}
    for group in timed:
        base, item = group["B1"]["summary"], group["A"]
        t = item["summary"]
        require(
            t["g4f_arm"] == "A"
            and t["index"] not in seen
            and all(t[k] == base[k] for k in ("phase", "pair", "cell", "suffix", "background", "g4c_stream"))
            and len(item["turns"]["bg"]) == len(item["mixed"]) == base["background"]
            and all(not row["ambiguous"] and len(row["mixed_positions"]) == 1 for row in item["mixed"]),
            "Unpaired G4H dynamic run or ambiguous background positions",
        )
        seen.add(t["index"])
    for label in ("B1", "R"):
        result[f"{label}_vs_A"] = g4g_events._contrast(timed, label, "A")
    result["arrival"]["A"] = g4g_events._arrival(group["A"] for group in timed)
    result["native_agree"] = {label: _agreed(timed, label) for label in ("E", "A")}
    return result
