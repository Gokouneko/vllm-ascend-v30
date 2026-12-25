# SPDX-License-Identifier: Apache-2.0
"""Shared parameters for the matched PCP length and prefix experiments."""

LENGTHS = (2048, 3072, 4096)
LONG_LENGTHS = (4096, 8192)
LONG_RULES = "4096:4,8192:4"
CHUNK_RULES = "8192:4"
SWEEP_LENGTHS = {"g523": LENGTHS, "g524": LENGTHS, "g525": LONG_LENGTHS, "g526": (8192,)}
PHASE_STAGES = ("g524", "g525", "g526")
WIDTH_STAGES = ("g521", *SWEEP_LENGTHS)


def phase_sweep(spec):
    return any(spec.get(stage) for stage in PHASE_STAGES)


def fixed_width(spec):
    return any(spec.get(stage) for stage in WIDTH_STAGES)
