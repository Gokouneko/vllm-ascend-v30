# SPDX-License-Identifier: Apache-2.0
"""Locate every G4C output branch and look for its sequences in same-arm repetitions."""

from __future__ import annotations

from g1_verify import require
from g4r_positions import _alignment, _position, position_review


def _input_key(item, stream):
    turns = item["turns"]
    bg = turns["bg"][stream]["prompt_sha256"]
    append = turns["append"]["prompt_sha256"]
    require(bg and append, "Missing G4C prompt identity")
    return item["summary"]["g4c_stream"], bg, append


def _controls(pairs, side, own, opposite, stream):
    # Exact sequence matches at another position describe variation. They do not repair a dropped pair.
    key = _input_key(own, stream)
    observations = []
    if key == _input_key(opposite, stream):
        for pair in pairs:
            peer = pair[side]
            trial = peer["summary"]["index"]
            if trial == own["summary"]["index"] or _input_key(peer, stream) != key:
                continue
            output = peer["turns"]["bg"][stream]["output_ids"]
            if output == own["turns"]["bg"][stream]["output_ids"]:
                match = "own"
            elif output == opposite["turns"]["bg"][stream]["output_ids"]:
                match = "opposite"
            else:
                match = "other"
            row = peer["mixed"][stream]
            observations.append(
                dict(
                    trial=trial,
                    mixed_position=_position(row),
                    vs_own_position=_alignment((own["mixed"][stream], row)),
                    output=match,
                )
            )
    return dict(
        eligible=len(observations),
        other_output_seen=any(r["output"] == "opposite" for r in observations) if observations else None,
        observations=observations,
    )


def events(pairs):
    """Describe verified B1/L comparisons for one shape and phase, including all excluded pairs."""
    pairs = list(pairs)
    ids = set()
    groups = set()
    for left, right in pairs:
        a, b = left["summary"], right["summary"]
        require(
            (a["append_arm"], b["append_arm"]) == ("B1", "L")
            and a["g4c_stream"] == b["g4c_stream"] in (1, 2)
            and a["phase"] in ("trace", "timing", "warmup"),
            "Expected G4C controls in B1/L order on the same input stream",
        )
        groups.add((a["cell"], a["phase"]))
        ids.update((a["index"], b["index"]))
    require(len(groups) <= 1 and len(ids) == 2 * len(pairs), "Cross-cell, cross-phase or duplicate G4C trials")
    review = position_review(pairs)
    details = []
    for (left, right), entry in zip(pairs, review["details"]):
        t = left["summary"]
        for event in entry["background"]:
            stream = event["stream"]
            details.append(
                dict(
                    event,
                    cell=t["cell"],
                    phase=t["phase"],
                    pair=entry["pair"],
                    trials=entry["trials"],
                    g4c_stream=t["g4c_stream"],
                    same_input=_input_key(left, stream) == _input_key(right, stream),
                    controls=dict(
                        B1=_controls(pairs, 0, left, right, stream), L=_controls(pairs, 1, right, left, stream)
                    ),
                )
            )
    return dict(
        changed=len(details),
        positions=review["positions"],
        changed_by_position=review["changed_by_position"],
        details=details,
    )
