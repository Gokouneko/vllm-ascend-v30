# SPDX-License-Identifier: Apache-2.0
"""Matched, interleaved pure decode batches on a single PR #19884 decoder."""

import random
from collections import namedtuple
from functools import lru_cache

from g1_verify import require
from g5_sweeps import CONTROL_SEED

LOADS = (1, 2, 4, 8, 12, 16, 20, 23, 24)
HIGH_LOADS = (32, 40, 48, 64)
HIGH_BASELINE = (1, 4, 16, 24)
PROMPT = 256
OUTPUT = 128
MAX_SEQS = 24
MODEL_LEN = 8192
MODES = ("graph", "eager")
DecoderLimits = namedtuple("DecoderLimits", "max_seqs budget kv_blocks")


def decoder_limits(loads):
    """Keep the original deployment up to 24. Size larger trials for pure decode only."""
    size = max(MAX_SEQS, max(loads))
    # Reserve for every stream's full prompt and output, plus the original 12 spare blocks.
    # The 8192-token prefill budget stays on P. D only needs one decode token per stream.
    return DecoderLimits(size, 512 if size > MAX_SEQS else 8192, size * ((PROMPT + OUTPUT + 127) // 128) + 12)


KV_BLOCKS = decoder_limits(LOADS).kv_blocks


@lru_cache(maxsize=8)
def _inputs(seed):
    # Preserve the G5.40 owner's prompt sequence. The first N prompts are
    # identical in every larger batch on the same seed, including across modes.
    rng = random.Random(f"g2-bg-{seed}")
    return tuple(tuple(rng.randrange(1000, 30000) for _ in range(PROMPT)) for _ in range(HIGH_LOADS[-1]))


def prompt(seed, index):
    return list(_inputs(seed)[index])


def measured_loads(loads, smoke):
    require(
        type(smoke) is bool
        and isinstance(loads, list)
        and len(loads) >= 3
        and all(type(n) is int and 1 <= n <= HIGH_LOADS[-1] for n in loads)
        and loads == sorted(set(loads))
        and loads[0] == 1,
        f"Use at least three increasing loads in 1..{HIGH_LOADS[-1]} starting at 1",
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
