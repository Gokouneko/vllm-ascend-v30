# SPDX-License-Identifier: Apache-2.0
"""Keep fixed-group HCCL communicators across appends while preserving G5.9 inputs."""

from itertools import permutations

from g5_plan import topology
from g58_plan import CASES
from g59_plan import check_retrieval, retrieval_trial

VARIANTS = ("native", "inline", "resident")
CHECKS = ("native", "serial", "batched")
CONTROLS = ("native", "batched", "no_readback")


def sequence(spec):
    stage = "g512" if spec.get("g512") else "g511" if spec.get("g511") else "g510"
    check_retrieval(spec, stage)
    variants = {"g510": VARIANTS, "g511": CHECKS, "g512": CONTROLS}[stage]
    pool = topology(spec)
    result, groups = [], {}

    def add(case, iteration, variant):
        arm = "native" if variant == "native" else "n6144"
        trial = retrieval_trial(spec, len(result), case, iteration, arm)
        if stage != "g510":
            trial["check"] = variant
            # Keep both PCP paths on the same physical communicator.
            if variant in ("serial", "batched", "no_readback"):
                variant = "resident"
        trial["variant"] = variant
        result.append(trial)
        if variant == "resident":
            route = pool.route(trial["owner"], trial["suffix"])
            groups.setdefault(route.members, case)

    # The first pass opens every pool and primes both operator paths on every owner.
    orders = list(permutations(variants))
    for iteration in range(len(orders) + 1):
        for case in range(len(CASES)):
            order = variants if not iteration else orders[(iteration - 1 + case) % len(orders)]
            for variant in order:
                add(case, iteration, variant)
    # All ranks close at the same safe boundary. No measured request or subsequent reuse pays this cost.
    for case in groups.values():
        add(case, len(orders) + 1, "drain")
    return result
