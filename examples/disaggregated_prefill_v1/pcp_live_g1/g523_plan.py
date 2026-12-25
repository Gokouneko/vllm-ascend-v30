# SPDX-License-Identifier: Apache-2.0
"""Cross three append lengths with two fixed owners, all six length orders and three widths."""

from itertools import permutations

from g5_sweeps import LENGTHS, LONG_LENGTHS
from g59_plan import check_retrieval
from g521_plan import width_trials

LENGTH_ORDERS = tuple(permutations(LENGTHS))
# Three iterations in each direction for the matched 4K / 8K comparison.
LONG_ORDERS = tuple(permutations(LONG_LENGTHS)) * 3
# Cases 0 and 2 retain the G5.21 4096 owners, on opposite physical pairs.
OWNERS = (0, 2)


def sequence(spec):
    check_retrieval(spec, "g523")
    return sweep(spec)


def sweep(spec, *, length_orders=LENGTH_ORDERS, **options):
    warmups = [(case, length) for length in length_orders[0] for case in OWNERS]

    def cases_for(iteration):
        # Rotate the starting owner while keeping the length order identical on both owners.
        owners = OWNERS if iteration % 2 else OWNERS[::-1]
        lengths = length_orders[iteration - 1]
        return [(case, length) for length in lengths for case in owners]

    return width_trials(spec, warmups, cases_for, **options)
