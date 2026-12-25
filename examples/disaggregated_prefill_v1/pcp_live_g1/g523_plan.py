# SPDX-License-Identifier: Apache-2.0
"""Cross three append lengths with two fixed owners, all six length orders and three widths."""

from itertools import permutations

from g59_plan import check_retrieval
from g521_plan import width_trials

LENGTHS = (2048, 3072, 4096)
LENGTH_ORDERS = tuple(permutations(LENGTHS))
# Cases 0 and 2 retain the G5.21 4096 owners, on opposite physical pairs.
OWNERS = (0, 2)


def sequence(spec):
    check_retrieval(spec, "g523")
    return sweep(spec)


def sweep(spec, **options):
    warmups = [(case, length) for length in LENGTHS for case in OWNERS]

    def cases_for(iteration):
        # Rotate the starting owner. Each owner visits all length permutations once.
        owners = OWNERS if iteration % 2 else OWNERS[::-1]
        lengths = LENGTH_ORDERS[iteration - 1]
        return [(case, length) for length in lengths for case in owners]

    return width_trials(spec, warmups, cases_for, **options)
