# SPDX-License-Identifier: Apache-2.0
"""Factorial controls for QKV, attention output, and MLP projection padding on the G5.3 inputs."""

from __future__ import annotations

from g53_plan import accuracy_trials

CASES = ((7, 4096, None), (5, 2048, 0))
MODULES = ("qkv", "out", "mlp")
MASKS = {
    "native": (),
    "split": (),
    "qkv": ("qkv",),
    "qkv_zero": ("qkv",),
    "out": ("out",),
    "mlp": ("mlp",),
    "qkv_out": ("qkv", "out"),
    "qkv_mlp": ("qkv", "mlp"),
    "out_mlp": ("out", "mlp"),
    "padded": MODULES,
    "split_repeat": (),
    "native_repeat": (),
}


def sequence(spec):
    result = accuracy_trials(spec, CASES, MASKS, "g54")
    for trial in result:
        modules = MASKS[trial["arm"]]
        trial.update(projections=list(modules), pad_projections=bool(modules))
    return result
