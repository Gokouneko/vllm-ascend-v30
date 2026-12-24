# SPDX-License-Identifier: Apache-2.0
"""Counterbalanced timing repeats and an independent diagnostic PCP run for every input."""

from g5_plan import topology
from g58_plan import CASES
from g59_plan import check_retrieval, retrieval_trial

ABBA = ("native1", "pcp1", "pcp2", "native2")
BAAB = ("pcp1", "native1", "native2", "pcp2")


def sequence(spec):
    layer = spec.get("g516")
    check_retrieval(spec, "g516" if layer else "g513")

    def order_for(iteration, case):
        # Each owner runs both orders three times, with opposite starts within a length.
        return ABBA if (iteration + case // 2) % 2 else BAAB

    return repeated_trials(spec, ("native1", "audit", "pcp1"), order_for, repeated=layer)


def repeated_trials(spec, warmup, order_for, *, repeated=False, collective=False):
    pool = topology(spec)
    result, groups = [], {}

    def add(case, iteration, slot):
        native = slot.startswith("native")
        audit = slot in ("audit", "drain")
        trial = retrieval_trial(spec, len(result), case, iteration, "native" if native else "n6144")
        trial.update(
            slot=slot,
            variant="native" if native else "drain" if slot == "drain" else "resident",
            check=("drain" if slot == "drain" else "batched") if audit else "native" if native else "no_readback",
            prefix_audit=audit,
        )
        if repeated or collective:
            from g514_plan import hot_settings

            trial.update(
                prefix_method="native" if native else "packed",
                **hot_settings(slot, repeated=repeated, collective=collective),
            )
        result.append(trial)
        if trial["variant"] == "resident":
            groups.setdefault(pool.route(trial["owner"], trial["suffix"]).members, case)

    for case in range(len(CASES)):
        for slot in warmup:
            add(case, 0, slot)
    for iteration in range(1, 7):
        for case in range(len(CASES)):
            order = order_for(iteration, case)
            for slot in (*order, "audit"):
                add(case, iteration, slot)
    for case in groups.values():
        add(case, 7, "drain")
    return result
