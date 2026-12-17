# SPDX-License-Identifier: Apache-2.0
"""Compare two real PCP layouts at fixed collective shapes and counts."""

from __future__ import annotations

import g3_plan
from g1_verify import require

LENGTHS = (1024, 2048, 4096)
BACKGROUNDS = (1, 8)


def trials(plan):
    require(plan.get("g3") is True and plan.get("g31") is True, "Expected a G3.1 plan")
    require(all(n in LENGTHS for n in plan["lengths"]), "Unsupported G3.1 append size")
    require(all(n in BACKGROUNDS for n in plan["backgrounds"]), "Unsupported G3.1 background count")
    # Both layouts are physical C steps, including the two calibrations. Retain G3's balanced order.
    return [dict(t, mode="C", layout="Z" if t["mode"] == "C" else "C") for t in g3_plan.trials(plan)]
