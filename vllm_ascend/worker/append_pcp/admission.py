# SPDX-License-Identifier: Apache-2.0
"""Experimental admission for one complete decoder-local append on a dedicated warm helper."""

from __future__ import annotations

from math import isfinite

# Both orders must show a shorter interruption and forward. The contribution of
# the peak to whole-stream TPOT is checked separately from the raw TPOT.
BENEFITS = ("bg_append_max_gap_ms", "bg_peak_excess_ms", "append_ttft_ms", "d_mixed_ms")
TPOT = "bg_tpot_mean_ms"


def _reason(row, decodes):
    if not row:
        return "uncalibrated"
    if row["unsafe"]:
        return "accuracy"
    if row["aligned"] < decodes or not row["focus_checked"]:
        return "trace_coverage"
    if row["pairs"] < 3:
        return "pair_coverage"
    for field in (*BENEFITS, TPOT):
        deltas = row["by_order"][field]
        if len(deltas) != 2 or any(type(v) not in (float, int) or not isfinite(v) for v in deltas):
            return "order_coverage"
        if field in BENEFITS and max(deltas) >= 0:
            return field
    if min(row["by_order"][TPOT]) > 0:
        return "tpot_regression"
    return "admit"


def decide(table, *, prefix, suffix, decodes, block, ready):
    """Use only this step's observed shape and an earlier calibration. Never interpolate."""
    if not ready:
        reason = "helper_unavailable"
    elif min(prefix, suffix, decodes, block) <= 0 or prefix % block or suffix % (4 * block):
        reason = "unsupported_layout"
    else:
        key = f"{prefix}/{suffix}/{decodes}"
        reason = _reason(table.get(key), decodes)
    return dict(prefix=prefix, suffix=suffix, decodes=decodes, reason=reason, mode="C" if reason == "admit" else "B1")
