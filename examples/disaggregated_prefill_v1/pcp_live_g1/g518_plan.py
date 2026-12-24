# SPDX-License-Identifier: Apache-2.0
"""Keep AllGather fixed and compare default and n6144 linear projections on the same inputs."""

from g1_verify import require
from g59_plan import check_retrieval
from g513_plan import repeated_trials
from g517_plan import _orders

METHODS = ("native", "stock", "tuned")
ORDERS = _orders(METHODS)
AUDITS = ("audit_stock", "audit_tuned")
WARMUP = ("native1", "audit_stock", "stock1", "audit_tuned", "tuned1")


def arm_for(slot):
    if slot in ("native1", "native2"):
        return "native"
    if slot in ("stock1", "stock2", "audit_stock"):
        return "split"
    if slot in ("tuned1", "tuned2", "audit_tuned", "drain"):
        return "n6144"
    raise ValueError("Unknown G5.18 slot")


def projection_settings(trial):
    """Check operator selection independently of the common Triton backend flag."""
    slot = trial["slot"]
    arm = arm_for(slot)
    local = arm == "native"
    tuned = arm == "n6144"
    require(
        trial["arm"] == arm
        and trial["mode"] == ("B1" if local else "C")
        and trial["operators"] == (["qkv", "out", "gate"] if tuned else [])
        and trial["gate_impl"] == ("n6144" if tuned else "original")
        and trial["pad_projections"] is False
        and trial["projections"] == []
        and trial["prefix_audit"] is (slot in AUDITS or slot == "drain"),
        "G5.18 projection selection or audit mismatch",
    )
    return dict(poll_ms=0 if local else 1, hot_method="native" if local else "gather")


def sequence(spec):
    check_retrieval(spec, "g518")
    orders = tuple(ORDERS)

    def order_for(iteration, case):
        return orders[(iteration - 1 + 3 * (case // 2)) % len(orders)]

    return repeated_trials(spec, WARMUP, order_for, audits=AUDITS, arm_for=arm_for)
