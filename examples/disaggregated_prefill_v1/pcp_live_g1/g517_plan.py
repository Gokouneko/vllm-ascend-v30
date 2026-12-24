# SPDX-License-Identifier: Apache-2.0
"""Compare native, layer broadcasts and AllGather in six mirrored orders per owner."""

from itertools import permutations

from g59_plan import check_retrieval
from g513_plan import repeated_trials

METHODS = ("native", "layer", "gather")
WARMUP = ("native1", "audit", "layer1", "gather1")


def _orders(methods=METHODS):
    result = {}
    for order in permutations(methods):
        slots = tuple(f"{m}1" for m in order) + tuple(f"{m}2" for m in reversed(order))
        result[slots] = "".join(m[0].upper() for m in (*order, *reversed(order)))
    return result


ORDERS = _orders()


def sequence(spec):
    check_retrieval(spec, "g517")
    orders = tuple(ORDERS)

    def order_for(iteration, case):
        # Each owner visits every order once. Stagger the two owners within a length.
        return orders[(iteration - 1 + 3 * (case // 2)) % len(orders)]

    return repeated_trials(spec, WARMUP, order_for, collective=True)
