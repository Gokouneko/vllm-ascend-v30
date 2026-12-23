# SPDX-License-Identifier: Apache-2.0
"""Compare replacement projections to both original mixed execution and an unsplit replacement."""

from g1_verify import require
from g53_plan import accuracy_trials
from g54_plan import CASES
from g54_plan import MODULES as PADDED

MODULES = ("qkv", "out", "gate", "down")
MASKS = {
    "native": (),
    "split": (),
    "padded": (),
    "qkv": ("qkv",),
    "out_mlp": ("out", "gate", "down"),
    "qkv_out_gate": ("qkv", "out", "gate"),
    "native_candidate": MODULES,
    "candidate": MODULES,
    "candidate_repeat": MODULES,
    "native_repeat": (),
}


def sequence(spec):
    require(spec.get("linear_backend") in ("triton", "ascendc"), "Missing G5.5 linear backend")
    result = accuracy_trials(spec, CASES, MASKS, "g55")
    for trial in result:
        trial.update(
            operators=list(MASKS[trial["arm"]]),
            projections=list(PADDED) if trial["pad_projections"] else [],
        )
    return result
