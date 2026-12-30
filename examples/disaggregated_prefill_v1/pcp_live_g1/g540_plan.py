# SPDX-License-Identifier: Apache-2.0
"""Cross matched single-step PCP4 appends with real decode streams on every helper."""

from itertools import groupby

import g538_plan
from g1_verify import require

LENGTHS = (2048, 3072, 4096, 6144)
LOADS = (0, 1, 4)


def sequence(spec):
    smoke = spec.get("g535_smoke", False)
    loads = spec.get("helper_loads")
    require(
        spec.get("g540_load") is True
        and type(spec.get("fixed_reuse", False)) is bool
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
    base = g538_plan.sequence(spec)
    jobs = []

    def add(job, n):
        index = len(jobs)
        jobs.append(dict(job, index=index, port=spec["link_port"] + index, helper_load=n))

    # Keep each ABBA/BAAB plus its independent audit intact. Rotate the helper
    # loads across the six matched seeds so each load occurs equally often first.
    def key(t):
        return t["iteration"], t["suffix"], t["background"]

    for (iteration, _, _), group in groupby(base[:-1], key=key):
        batch = list(group)
        shift = (iteration - 1) % len(loads)
        order = loads[shift:] + loads[:shift] if iteration else loads[::-1]
        for n in order:
            for job in batch:
                add(job, n)
    # All physical ranks share one resident group. Close it once, without background helpers.
    add(base[-1], 0)
    return jobs
