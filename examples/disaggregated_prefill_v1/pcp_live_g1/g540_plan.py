# SPDX-License-Identifier: Apache-2.0
"""Cross matched single-step PCP4 appends with real decode streams on every helper."""

from itertools import groupby

import g538_plan
from g1_verify import require
from g5_sweeps import CONTROL_SEED, MOE_LENGTHS

LENGTHS = MOE_LENGTHS
# The short wake has completed before the helper starts its own streams.
# The external PCP shard uses no additional vLLM sequence slot on that D.
LOADS = (0, 1, 2, 3, 4, 5, 6, 8, 16, 24)
LONG_8_HELPERS = (2, 3, 4)
DEFAULT_HELPER_LOADS = (0, 4, 16)
# G5.41 light-load reference and the two owner loads exercised with a real
# 2048-token append. Neither higher load is a measured saturation point.
DEFAULT_OWNER_LOADS = (2, 24, 32)
# Across these two sets of six new prompts each of four record shards appears three times.
CONFIRM_BASES = (49986, 59988)
CONFIRM_LOADS = (4, 5, 6)
VALIDATION_BASE = 69988
VALIDATION_LOADS = (2, 4, 5)
VALIDATION_LENGTHS = (3072, 4096)
HOLDOUT_BASES = (*CONFIRM_BASES, VALIDATION_BASE)


def check_seed(seed, smoke, answer, owners, helpers, lengths):
    if seed == VALIDATION_BASE:
        require(
            type(seed) is int
            and not smoke
            and answer is True
            and owners in ([24], [32])
            and tuple(helpers) == VALIDATION_LOADS
            and tuple(lengths) == VALIDATION_LENGTHS,
            "G5.40 validation needs one owner load (24 or 32), helpers 2,4,5 and both 3072,4096 with answer reuse",
        )
        return
    if seed != CONTROL_SEED:
        require(
            type(seed) is int
            and seed in CONFIRM_BASES
            and not smoke
            and answer is True
            and owners == [24]
            and tuple(helpers) == CONFIRM_LOADS
            and lengths == [4096],
            "G5.40 holdouts require answer reuse, owner 24, helpers 4,5,6 and 4096 tokens",
        )


def check_3072(seed, smoke, answer, owners, helpers, lengths):
    require(
        seed == CONTROL_SEED
        and not smoke
        and answer is True
        and owners == [32]
        and helpers == [4, 5]
        and lengths == [3072],
        "G5.40 matched 3072 requires owner 32, helpers 4,5, answer reuse and the original six seeds",
    )


def confirm_order(iteration, loads=CONFIRM_LOADS):
    # Rotate every two seeds so helper order isn't locked to ABBA versus BAAB.
    shift = ((iteration - 1) // 2) % len(loads)
    order = loads[shift:] + loads[:shift]
    return order if iteration % 2 else order[::-1]


def long_helper_order(lengths, loads):
    # Retain the original rotations for previously supported grids.
    return lengths == [8192] and (len(loads) == 2 or tuple(loads) == LONG_8_HELPERS)


def coverage(lengths, owner_loads, helper_loads):
    """Show which factors can actually be compared within this run."""
    axes = {"tokens": lengths, "owner": owner_loads, "per-helper": helper_loads}
    fixed = [f"{name}={values[0]}" for name, values in axes.items() if len(values) == 1]
    cells = len(lengths) * len(owner_loads) * len(helper_loads)
    detail = "fixed " + ", ".join(fixed) if fixed else "all three factors vary"
    unit = "combination" if cells == 1 else "combinations"
    return f"G5.40 coverage: {cells} {unit} ({detail})"


def sequence(spec):
    smoke = spec.get("g535_smoke", False)
    loads = spec.get("helper_loads")
    require(
        spec.get("g540_load") is True
        and type(spec.get("fixed_reuse", False)) is bool
        and type(spec.get("answer_reuse", False)) is bool
        and not (spec.get("fixed_reuse") and spec.get("answer_reuse"))
        and not spec.get("g539_chunked")
        and not spec.get("g538_four_streams")
        and spec.get("g538_single_owner", False) is (not smoke)
        and all(n in LENGTHS for n in spec["lengths"])
        and isinstance(loads, list)
        and loads
        and all(type(n) is int and n in LOADS for n in loads)
        and loads == sorted(set(loads)),
        f"G5.40 requires the last owner, lengths from {LENGTHS} and increasing per-helper loads from {LOADS}",
    )
    seed = spec["seed"]
    check_seed(seed, smoke, spec.get("answer_reuse"), spec.get("owner_loads"), loads, spec["lengths"])
    match_3h = spec.get("g540_match_3h", False)
    if match_3h:
        check_3072(seed, smoke, spec.get("answer_reuse"), spec.get("owner_loads"), loads, spec["lengths"])
    reverse = spec.get("g540_reverse_arms", False)
    require(
        type(reverse) is bool and (not reverse or seed == VALIDATION_BASE), "Reverse arms only for G5.40 validation"
    )
    base = g538_plan.sequence(spec, seed_base=seed, reverse_arms=reverse or seed == CONFIRM_BASES[1])
    jobs = []

    def add(job, n):
        index = len(jobs)
        if match_3h:
            job = dict(job, g540_match_3h=True)
        jobs.append(dict(job, index=index, port=spec["link_port"] + index, helper_load=n))

    # Rotate whole ABBA/BAAB groups plus their audit. With the three default
    # loads, each is first twice across the six matched seeds.
    def key(t):
        return t["iteration"], t["suffix"], t["background"]

    for (iteration, _, _), group in groupby(base[:-1], key=key):
        batch = list(group)
        shift = (iteration - 1) % len(loads)
        # Four loads cannot occupy each position equally over six seeds. Mirror
        # the first three rotations so each pair runs in both orders three times.
        # Only apply this to the new profile to preserve archived trial indices.
        mirror = loads == [4, 5, 6, 8] and iteration > 3
        if mirror:
            shift = iteration - 4
        order = loads[shift:] + loads[:shift] if iteration else loads[::-1]
        if mirror:
            order.reverse()
        if (match_3h or seed in HOLDOUT_BASES or long_helper_order(spec["lengths"], loads)) and iteration:
            order = confirm_order(iteration, loads)
        for n in order:
            for job in batch:
                add(job, n)
    # All physical ranks share one resident group. Close it once, without background helpers.
    add(base[-1], 0)
    return jobs
