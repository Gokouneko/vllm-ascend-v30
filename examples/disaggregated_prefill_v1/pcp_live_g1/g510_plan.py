# SPDX-License-Identifier: Apache-2.0
"""Keep fixed-group HCCL communicators across appends while preserving G5.9 inputs."""

from itertools import permutations

from g5_plan import topology
from g58_plan import CASES
from g59_plan import check_retrieval, retrieval_trial

VARIANTS = ("native", "inline", "resident")
CHECKS = ("native", "serial", "batched")


def sequence(spec):
    readback = spec.get("g511")
    check_retrieval(spec, "g511" if readback else "g510")
    variants = CHECKS if readback else VARIANTS
    pool = topology(spec)
    result, groups = [], {}

    def add(case, iteration, variant):
        arm = "native" if variant == "native" else "n6144"
        trial = retrieval_trial(spec, len(result), case, iteration, arm)
        if readback:
            trial["check"] = variant
            # Both verification methods use the same physical communicator.
            if variant in ("serial", "batched"):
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
