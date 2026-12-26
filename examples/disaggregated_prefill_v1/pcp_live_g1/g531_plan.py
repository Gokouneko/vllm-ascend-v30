# SPDX-License-Identifier: Apache-2.0
"""Interleave decode loads and append lengths while keeping PCP width and owner fixed."""

from itertools import permutations

from g1_verify import require
from g5_sweeps import LENGTHS, TRIGGER_LOADS, TRIGGER_RULES
from g59_plan import check_retrieval, retrieval_trial
from g513_plan import ABBA, BAAB
from g520_plan import WARMUP, projection_settings
from g523_plan import LENGTH_ORDERS, OWNERS

LOAD_ORDERS = tuple(permutations(TRIGGER_LOADS))


def _conditions():
    # Both owners see all six length orders. For each owner/length the six seeds
    # also visit every load order, with both timing orders in every cell.
    for iteration, lengths in enumerate(LENGTH_ORDERS, 1):
        for case in OWNERS if iteration % 2 else OWNERS[::-1]:
            for length in lengths:
                shift = LENGTHS.index(length) + OWNERS.index(case)
                loads = LOAD_ORDERS[(iteration - 1 + shift) % len(LOAD_ORDERS)]
                for load in loads:
                    order = ABBA if (iteration + shift + TRIGGER_LOADS.index(load)) % 2 else BAAB
                    yield case, iteration, length, load, order


def sequence(spec):
    check_retrieval(spec, "g520", rules=TRIGGER_RULES, lengths=LENGTHS)
    require(
        spec.get("g531_trigger") is True and type(spec.get("budget")) is int and spec["budget"] == 8192,
        "G5.31 requires the same 8192-token scheduler budget as G5.23",
    )
    return grid(spec, LENGTHS, TRIGGER_LOADS, _conditions())


def grid(spec, lengths, loads, conditions):
    """Use identical warm-up, timing and audit paths for training and confirmation."""
    jobs = []

    def add(case, iteration, suffix, background, slot):
        native = slot.startswith("native")
        audit = slot in ("audit", "drain")
        item = retrieval_trial(spec, len(jobs), case, iteration, "native" if native else "split")
        item.update(
            suffix=suffix,
            background=background,
            slot=slot,
            g531_trigger=True,
            variant="native" if native else "drain" if slot == "drain" else "resident",
            check="drain" if slot == "drain" else "batched" if audit else "native" if native else "no_readback",
            prefix_method="native" if native else "packed",
            prefix_audit=audit,
        )
        item.update(projection_settings(item))
        jobs.append(item)

    for case in OWNERS:
        for length in lengths:
            for load in loads:
                for slot in WARMUP:
                    add(case, 0, length, load, slot)

    for case, iteration, length, load, order in conditions:
        for slot in (*order, "audit"):
            add(case, iteration, length, load, slot)

    # All lengths share a single four-card group.
    add(OWNERS[0], 7, lengths[0], loads[0], "drain")
    return jobs
