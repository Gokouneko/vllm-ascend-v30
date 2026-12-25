# SPDX-License-Identifier: Apache-2.0
"""Replay the G5.23 prompts with local, prime-time and append-time prefix preparation."""

import g521_plan
from g1_verify import require
from g59_plan import check_retrieval
from g517_plan import _orders
from g523_plan import LENGTH_ORDERS, LONG_ORDERS, sweep

METHODS = ("native", "early", "late")
ORDERS = _orders(METHODS)
AUDITS = ("audit_early", "audit_late")
WARMUP = ("native1", "audit_early", "early1", "audit_late", "late1")
WIDTHS = {f"{method}{i}": 1 if method == "native" else 4 for method in METHODS for i in (1, 2)}
WIDTHS.update(audit_early=4, audit_late=4)


def phase_for(slot):
    if slot in ("native1", "native2"):
        return "native"
    return "append" if slot in ("late1", "late2", "audit_late") else "prime"


def projection_settings(trial):
    require(trial.get("prefix_phase") == phase_for(trial["slot"]), "Unexpected G5.24 prefix phase")
    return g521_plan.projection_settings(trial, widths=WIDTHS, audits=AUDITS)


def sequence(spec):
    check_retrieval(spec, "g525" if spec.get("g525") else "g524")
    return sweep(
        spec,
        length_orders=LONG_ORDERS if spec.get("g525") else LENGTH_ORDERS,
        widths=WIDTHS,
        audits=AUDITS,
        warmup=WARMUP,
        orders=ORDERS,
        phase_for=phase_for,
    )
