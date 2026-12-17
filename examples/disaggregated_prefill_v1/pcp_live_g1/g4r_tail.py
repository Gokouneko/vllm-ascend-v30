# SPDX-License-Identifier: Apache-2.0
"""Compare verified follow-up decodes by absolute output index, even when injection steps differ."""

from __future__ import annotations

from g32_plan import FOCUS


def compare_tail(left, right, first_output):
    """Describe the shared interval after both mixed steps. This never changes pair eligibility."""
    positions = [r["mixed"][FOCUS]["mixed_positions"] for r in (left, right)]
    mixed = [p[0] if len(p) == 1 else None for p in positions]
    result = dict(
        status="unavailable",
        mixed_positions=mixed,
        same_mixed_position=None if None in mixed else mixed[0] == mixed[1],
        compared=0,
    )
    tails = [r["trace"].get("tail") for r in (left, right)]
    if None in mixed or not all(tails):
        return result

    # Tail row zero generates the output immediately after that arm's own mixed step.
    starts = [p + 1 for p in mixed]
    start = max(starts)
    stop = min(s + len(t["widths"]) for s, t in zip(starts, tails))
    if first_output is not None:
        # Include the step producing the first different token. Later steps receive different inputs.
        stop = min(stop, first_output + 1)
    if start >= stop:
        return dict(result, status="no_overlap")
    if any("hidden" not in t or None in t["slots"] for t in tails):
        return result

    result.update(status="compared", start=start, end=stop - 1, compared=stop - start)
    layout = ("widths", "slots", "rows")
    for key in (*layout, "hidden"):
        a, b = (t[key][start - s : stop - s] for t, s in zip(tails, starts))
        result[f"first_{key}"] = next((i for i, (x, y) in enumerate(zip(a, b), start) if x != y), None)
    for pos in (result["first_hidden"], first_output):
        if pos is not None and start <= pos < stop:
            result[f"at_{pos}"] = [[t[k][pos - s] for k in layout] for t, s in zip(tails, starts)]
    return result
