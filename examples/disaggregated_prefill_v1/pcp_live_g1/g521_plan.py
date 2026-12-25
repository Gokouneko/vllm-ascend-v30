# SPDX-License-Identifier: Apache-2.0
"""Compare fixed PCP widths on identical prompts at one owner-side decode load."""

from g1_verify import require
from g5_plan import resolve, topology
from g58_plan import CASES
from g59_plan import check_retrieval, retrieval_trial
from g517_plan import _orders

METHODS = ("native", "two", "four")
ORDERS = _orders(METHODS)
AUDITS = ("audit_two", "audit_four")
WARMUP = ("native1", "audit_two", "two1", "audit_four", "four1")
WIDTHS = {f"{method}{i}": width for method, width in zip(METHODS, (1, 2, 4)) for i in (1, 2)}
WIDTHS.update(audit_two=2, audit_four=4)


def projection_settings(trial, *, widths=WIDTHS, audits=AUDITS):
    slot = trial["slot"]
    width = trial["g521_width"]
    local = width == 1
    require(
        type(width) is int
        and (width in widths.values() and not local if slot == "drain" else widths.get(slot) == width)
        and type(trial["background"]) is int
        and trial["background"] == 16
        and trial["arm"] == ("native" if local else "split")
        and trial["mode"] == ("B1" if local else "C")
        and trial["operators"] == []
        and trial["gate_impl"] == "original"
        and trial["pad_projections"] is False
        and trial["projections"] == []
        and trial["prefix_audit"] is (slot in audits or slot == "drain"),
        "This experiment requires the scheduled width, 16 decode streams and default projections",
    )
    return dict(poll_ms=0 if local else 1, hot_method="native" if local else "gather")


def sequence(spec):
    check_retrieval(spec, "g521")
    cases = [(case, CASES[case][1]) for case in range(len(CASES))]
    return width_trials(spec, cases, lambda iteration: cases)


def width_trials(
    spec, warmups, cases_for, *, widths=WIDTHS, audits=AUDITS, warmup=WARMUP, orders=ORDERS, phase_for=None
):
    """A case index selects the original owner and seed. The length may be varied separately."""
    pool = topology(spec)
    result, groups = [], {}

    def add(key, iteration, slot, width=None):
        case, suffix = key
        if width is None:
            width = widths[slot]
        native = width == 1
        audit = slot in audits or slot == "drain"
        trial = retrieval_trial(spec, len(result), case, iteration, "native" if native else "split")
        trial.update(
            suffix=suffix,
            background=spec["background"],
            g521_width=width,
            slot=slot,
            variant="native" if native else "drain" if slot == "drain" else "resident",
            check=("drain" if slot == "drain" else "batched") if audit else "native" if native else "no_readback",
            prefix_method="native" if native else "packed",
            prefix_audit=audit,
        )
        if phase_for:
            trial["prefix_phase"] = phase_for(slot)
        trial.update(projection_settings(trial, widths=widths, audits=audits))
        result.append(trial)
        if trial["variant"] == "resident":
            route = resolve(pool, trial, trial["suffix"])
            groups.setdefault(route.members, (key, width))

    for key in warmups:
        for slot in warmup:
            add(key, 0, slot)
    orders = tuple(orders)
    for iteration in range(1, 7):
        for key in cases_for(iteration):
            order = orders[(iteration - 1 + 3 * (key[0] // 2)) % len(orders)]
            for slot in (*order, *audits):
                add(key, iteration, slot)
    for key, width in groups.values():
        add(key, 7, "drain", width)
    return result
