# SPDX-License-Identifier: Apache-2.0
"""Cross the same six 4096-token inputs with two owners, two loads and three prefix paths."""

from g1_verify import require
from g5_sweeps import CONTROL_LENGTHS, CONTROL_RULES, CONTROL_SEED
from g59_plan import check_retrieval, retrieval_trial
from g517_plan import _orders
from g520_plan import LOADS, projection_settings
from g523_plan import OWNERS

ORDERS = _orders(("native", "warm", "pcp"))
WARMUP = ("native1", "audit", "warm1", "pcp1")


def sequence(spec):
    check_retrieval(spec, "g520", rules=CONTROL_RULES, lengths=CONTROL_LENGTHS)
    smoke = spec.get("g535_smoke", False)
    require(
        spec.get("g531_trigger") is True
        and spec.get("g534_control") is True
        and not spec.get("g532_confirm")
        and type(smoke) is bool
        and (not smoke or spec.get("g535_moe") is True)
        and type(spec.get("budget")) is int
        and spec["budget"] == 8192
        and spec["seed"] == CONTROL_SEED,
        "G5.34 requires the matched control seed and the original single-step budget",
    )
    jobs = []

    def add(case, iteration, background, slot):
        prepare = slot.startswith("warm")
        local = prepare or slot.startswith("native")
        audit = slot in ("audit", "drain")
        item = retrieval_trial(spec, len(jobs), case, iteration, "native" if local else "split")
        item.update(
            # The older sweep assigned disjoint seeds by owner. Hold inputs fixed across devices here.
            seed=spec["seed"] + iteration,
            background=background,
            slot=slot,
            g531_trigger=True,
            g534_control=True,
            prepare_only=prepare,
            variant="native" if local else "drain" if slot == "drain" else "resident",
            check="drain" if slot == "drain" else "batched" if audit else "native" if local else "no_readback",
            prefix_method="native" if local else "packed",
            prefix_audit=audit,
        )
        if spec.get("g535_moe"):
            item["g535_moe"] = True
        if spec.get("g536_low_memory"):
            require(spec.get("g536_graph") is True, "Low-memory trials require G5.36")
            item["g536_low_memory"] = True
        item.update(projection_settings(item))
        jobs.append(item)

    if smoke:
        # One four-stream input, all three paths in both directions, one independent audit.
        for slot in WARMUP:
            add(OWNERS[0], 0, LOADS[0], slot)
        for slot in (*next(iter(ORDERS)), "audit"):
            add(OWNERS[0], 1, LOADS[0], slot)
        add(OWNERS[0], 7, LOADS[0], "drain")
        return jobs

    for case in OWNERS:
        for load in LOADS:
            for slot in WARMUP:
                add(case, 0, load, slot)

    orders = tuple(ORDERS)
    for i in range(len(orders)):
        # Alternate the first owner. Each owner visits each load first three times.
        for case in OWNERS if i % 2 == 0 else OWNERS[::-1]:
            owner = OWNERS.index(case)
            loads = LOADS if (owner + (i >= 3)) % 2 == 0 else LOADS[::-1]
            for load in loads:
                order = orders[(i + 3 * owner + LOADS.index(load)) % len(orders)]
                for slot in (*order, "audit"):
                    add(case, i + 1, load, slot)
    add(OWNERS[0], 7, LOADS[0], "drain")
    return jobs
