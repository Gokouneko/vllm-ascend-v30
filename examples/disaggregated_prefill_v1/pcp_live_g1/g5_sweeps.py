# SPDX-License-Identifier: Apache-2.0
"""Shared parameters for the matched PCP length and prefix experiments."""

LENGTHS = (2048, 3072, 4096)
TRIGGER_LOADS = (4, 8, 16)
G540_OWNER_LOADS = (2, 4, 8, 16, 24, 32)
TRIGGER_RULES = ",".join(f"{n}:4" for n in LENGTHS)
CONFIRM_LENGTHS = (2560, 3072, 3584, 4096)
CONFIRM_LOADS = (4, 16)
CONFIRM_RULES = ",".join(f"{n}:4" for n in CONFIRM_LENGTHS)
CONFIRM_SEED = 29886
CONTROL_LENGTHS = (4096,)
CONTROL_RULES = "4096:4"
CONTROL_SEED = 39986
MOE_LENGTHS = (2048, 3072, 4096, 6144, 8192)
LONG_LENGTHS = (4096, 8192)
LONG_RULES = "4096:4,8192:4"
CHUNK_RULES = "8192:4"
CHUNK_STEPS = {"g526": 4, "g527": 2}
LONG_SWEEP_RULES = {"g525": LONG_RULES, **dict.fromkeys(CHUNK_STEPS, CHUNK_RULES)}
SWEEP_LENGTHS = {"g523": LENGTHS, "g524": LENGTHS, "g525": LONG_LENGTHS, **dict.fromkeys(CHUNK_STEPS, (8192,))}
PHASE_STAGES = ("g524", "g525", *CHUNK_STEPS)
WIDTH_STAGES = ("g521", *SWEEP_LENGTHS)


def owner_sequences(owner_loads):
    # Leave one slot for the append, including when every background stream is active.
    return max(24, 1 + max(owner_loads or (0,)))


def decoder_budget(lengths, owner_loads=None, *, match_3h=False):
    # P keeps the 8192-token prime. D only schedules the uncached suffix and decodes.
    mixed = max(max(lengths), 4096 if match_3h else 0) + 128
    return mixed if owner_sequences(owner_loads) > 24 else max(8192, mixed)


def chunk_stage(spec):
    stages = [stage for stage in (*CHUNK_STEPS, "g539_chunked") if spec.get(stage)]
    if len(stages) > 1:
        raise ValueError("Choose only one decoder schedule comparison")
    return stages[0] if stages else None


def phase_sweep(spec):
    return any(spec.get(stage) for stage in (*PHASE_STAGES, "g539_chunked"))


def fixed_width(spec):
    return any(spec.get(stage) for stage in WIDTH_STAGES)
