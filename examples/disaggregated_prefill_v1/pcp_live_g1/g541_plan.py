# SPDX-License-Identifier: Apache-2.0
"""Matched, interleaved pure decode batches on a single PR #19884 decoder."""

import random
from functools import lru_cache

from g1_verify import require
from g5_sweeps import CONTROL_SEED

LOADS = (1, 2, 4, 8, 12, 16, 20, 23, 24)
PROMPT = 256
OUTPUT = 128
MAX_SEQS = 24
KV_BLOCKS = MAX_SEQS * ((PROMPT + OUTPUT) // 128) + 12
MODEL_LEN = 8192
MODES = ("graph", "eager")


@lru_cache(maxsize=8)
def _inputs(seed):
    # Preserve the G5.40 owner's prompt sequence. The first N prompts are
    # identical in every larger batch on the same seed, including across modes.
    rng = random.Random(f"g2-bg-{seed}")
    return tuple(tuple(rng.randrange(1000, 30000) for _ in range(PROMPT)) for _ in range(MAX_SEQS))


def prompt(seed, index):
    return list(_inputs(seed)[index])


def measured_loads(loads, smoke):
    require(
        type(smoke) is bool
        and isinstance(loads, list)
        and len(loads) >= 3
        and all(type(n) is int and 1 <= n <= MAX_SEQS for n in loads)
        and loads == sorted(set(loads))
        and loads[0] == 1,
        "Use at least three increasing loads in 1..24 starting at 1",
    )
    if smoke:
        # Keep the full capture list and actually exercise the largest batch.
        return [1, 4 if 4 in loads[1:-1] else loads[1], loads[-1]]
    return loads


def trials(spec):
    smoke = spec["smoke"]
    loads = measured_loads(spec["loads"], smoke)
    jobs = []

    def add(load, iteration):
        jobs.append(dict(index=len(jobs), load=load, seed=CONTROL_SEED + iteration, warmup=iteration == 0))

    for load in reversed(loads):
        add(load, 0)
    for i in range(1 if smoke else 6):
        # Mirror each pair and rotate the starting load for the next pair.
        shift = (i // 2) * len(loads) // 3
        order = loads[shift:] + loads[:shift]
        for n in order[::-1] if i % 2 else order:
            add(n, i + 1)
    return jobs
