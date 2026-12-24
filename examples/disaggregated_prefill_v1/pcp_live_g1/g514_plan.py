# SPDX-License-Identifier: Apache-2.0
"""Counterbalance four paths per length, with an independent full audit for each input."""

from g5_plan import topology
from g58_plan import CASES
from g59_plan import check_retrieval, retrieval_trial

TIMED = ("native", "indexed", "spans", "packed")
SLOTS = (*TIMED, "audit")


HOT = ("native", "packed", "poll", "layer")


def hot_settings(slot, *, repeated=False, collective=False):
    if collective:
        if slot in ("native1", "native2"):
            return dict(poll_ms=0, hot_method="native")
        if slot in ("layer1", "layer2"):
            return dict(poll_ms=1, hot_method="layer")
        if slot in ("gather1", "gather2", "audit", "drain"):
            return dict(poll_ms=1, hot_method="gather")
        raise ValueError("Invalid G5.17 slot")
    if repeated:
        if slot in ("native1", "native2"):
            slot = "native"
        elif slot in ("pcp1", "pcp2"):
            slot = "layer"
        elif slot not in ("audit", "drain"):
            raise ValueError("Invalid G5.16 slot")
    if slot == "native":
        return dict(poll_ms=0, hot_method="native")
    if slot == "packed":
        return dict(poll_ms=10, hot_method="serial")
    if slot == "poll":
        return dict(poll_ms=1, hot_method="serial")
    if slot in ("layer", "audit", "drain"):
        return dict(poll_ms=1, hot_method="layer")
    raise ValueError("Invalid G5.15 slot")


def sequence(spec):
    hot = spec.get("g515")
    check_retrieval(spec, "g515" if hot else "g514")
    timed = HOT if hot else TIMED
    pool = topology(spec)
    result, groups = [], {}

    def add(case, iteration, slot):
        native = slot == "native"
        audit = slot in ("audit", "drain")
        trial = retrieval_trial(spec, len(result), case, iteration, "native" if native else "n6144")
        trial.update(
            slot=slot,
            variant="native" if native else "drain" if slot == "drain" else "resident",
            check=("drain" if slot == "drain" else "batched") if audit else "native" if native else "no_readback",
            prefix_audit=audit,
            prefix_method="packed" if audit or (hot and not native) else slot,
            **(hot_settings(slot) if hot else {}),
        )
        result.append(trial)
        if trial["variant"] == "resident":
            groups.setdefault(pool.route(trial["owner"], trial["suffix"]).members, case)

    for case in range(len(CASES)):
        # Validate both span layouts before their first timed run.
        for slot in (timed[0], timed[1], "audit", *timed[2:]):
            add(case, 0, slot)
    for iteration in range(1, 7):
        for case in range(len(CASES)):
            # Each length has 12 inputs. Each position and ordered neighbour occurs three times.
            start = iteration - 1 + 2 * (case // 2)
            for offset in (0, 1, -1, 2):
                add(case, iteration, timed[(start + offset) % 4])
            add(case, iteration, "audit")
    for case in groups.values():
        add(case, 7, "drain")
    return result
