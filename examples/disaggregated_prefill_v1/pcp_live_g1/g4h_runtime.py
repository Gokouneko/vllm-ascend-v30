# SPDX-License-Identifier: Apache-2.0
"""Trial-only dispatch at the verified mixed step. Both ranks recompute the same frozen rule."""

from __future__ import annotations

import g4f_plan
from g1_verify import require


def decide(label, *, prefix, suffix, decodes, block, ready):
    """E is the always-split control. A tests one exact G4G shape without interpolating a threshold."""
    require(label in ("A", "E"), "Expected a routed G4H arm")
    if not ready:
        reason = "helper_unavailable"
    elif prefix != 8192 or block != 128 or (suffix, decodes) not in g4f_plan.SHAPES:
        reason = "unsupported_layout"
    elif label == "E":
        reason = "forced"
    elif suffix != 4096:
        reason = "other_length"
    elif decodes != 8:
        reason = "other_load"
    else:
        reason = "candidate"
    return dict(
        label=label,
        prefix=prefix,
        suffix=suffix,
        decodes=decodes,
        block=block,
        reason=reason,
        mode="C" if reason in ("candidate", "forced") else "B1",
    )


def select(worker, output, request, peers, layout):
    # Do not consult the trial's planned background count or output metrics to decide.
    return decide(
        worker._trial["g4f_arm"],
        prefix=request.num_computed_tokens,
        suffix=output.num_scheduled_tokens[request.req_id],
        decodes=len(peers),
        block=layout.block,
        ready=worker._g2_channel is not None,
    )


def fields(trial, decision):
    """Resolve only the physical path. Keep the assigned label even when A stays native."""
    label = trial["g4f_arm"]
    require(
        trial["mode"] == "AUTO"
        and label == decision["label"]
        and trial["phase"] in ("warmup", "timing")
        and trial["append_arm"] == ("AUTO" if label == "A" else "E")
        and trial["accuracy_only"] is False
        and trial["g4_candidate"] == "OM"
        and (trial["background"], trial["suffix"]) == (decision["decodes"], decision["suffix"]),
        "Invalid G4H assignment",
    )
    split = decision["mode"] == "C"
    result = dict(g4h=True, g4f=True, accuracy_only=False, g4f_arm=label, append_arm="E" if split else "B1")
    if split:
        result["row_plan"] = g4f_plan.geometry("D", decision["decodes"], decision["suffix"], "E")
    return result


def check_entry(entry, trial, layout):
    """Reject a conflicting D decision before H reserves any transfer or acknowledges the request."""
    expected = decide(
        trial["g4f_arm"],
        prefix=layout.prefix,
        suffix=2 * layout.half,
        decodes=len(entry["peers"]),
        block=layout.block,
        ready=True,
    )
    require(
        entry["decision"] == expected
        and entry["mode"] == expected["mode"]
        and entry["scheduled"] == expected["suffix"] + expected["decodes"]
        and all(entry.get(k) == v for k, v in fields(trial, expected).items())
        and ("row_plan" in entry) == (expected["mode"] == "C"),
        "G4H helper disagrees on route or frozen rows",
    )
    return expected["mode"] == "C"
