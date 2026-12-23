# SPDX-License-Identifier: Apache-2.0
"""Unpadded candidates for the two projections where G5.6 did not reproduce native outputs."""

from g1_verify import require
from g56_plan import native_trials

PROJECTIONS = ("out", "gate")
SHIFT = 1024


def candidates(key, split_k):
    require(key in PROJECTIONS, "Unexpected G5.7 projection")
    base = ["original", "triton", "nd", "n1024"]
    if key == "gate":
        base.extend(("n2048", "n4096", "n6144"))
    if split_k:
        base.extend(("splitk2", "splitk4"))
    return base


def sequence(spec):
    require(
        spec.get("g57") is True
        and not spec.get("g56")
        and spec.get("tile_k") is None
        and type(spec.get("no_split_k")) is bool,
        "Expected a G5.7 projection replay",
    )
    return native_trials(spec)
