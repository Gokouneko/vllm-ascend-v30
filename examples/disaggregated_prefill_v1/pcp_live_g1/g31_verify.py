# SPDX-License-Identifier: Apache-2.0
"""Validate G3.1 partition evidence and calculate Z minus C without any native-baseline labels."""

from __future__ import annotations

from statistics import median

import g3_verify
from g1_verify import require
from g3_metrics import timing_pairs

_FIELDS = (
    "bg_append_max_gap_ms",
    "append_ttft_ms",
    "bg_tpot_mean_ms",
    "bg_tpot_without_peak_ms",
    "bg_peak_excess_ms",
    "bg_first32_gap_ms",
    "bg_first32_minus_pre_ms",
    "bg_pre_send_gap_ms",
    "d_mixed_ms",
    "d_exchange_ms",
    "h_forward_ms",
    "h_exchange_ms",
)


def _median(values):
    return None if None in values else median(values)


def summarize(records):
    """Every measured pair compares the same load on one link. The initial Z and C are unmeasured."""
    require(len(records) in (6, 10), "Expected two or four G3.1 pairs")
    expected = ["Z", "C"] + ["C", "Z", "Z", "C"] * ((len(records) - 2) // 4)
    for i, t in enumerate(records):
        require(t["layout"] == expected[i] and t["mode"] == "C" and t["pair"] == i // 2, "Wrong G3.1 pair order")
    measured = records[2:]
    pairs = list(zip(measured[::2], measured[1::2]))
    orders = [f"{a['layout']}_{b['layout']}" for a, b in pairs]
    summary, deltas = {}, {}
    by_order = {"C_Z": {}, "Z_C": {}}
    for field in _FIELDS:
        c = [t["metrics"][field] for t in measured if t["layout"] == "C"]
        z = [t["metrics"][field] for t in measured if t["layout"] == "Z"]
        diff = [b - a if None not in (a, b) else None for a, b in zip(c, z)]
        deltas[field] = diff
        complete = None not in diff
        summary[field] = dict(
            c_median_ms=_median(c),
            z_median_ms=_median(z),
            valid_pairs=len(diff) - diff.count(None),
            z_wins=sum(d < 0 for d in diff) if complete else None,
            median_ms=_median(diff),
            min_ms=min(diff) if complete else None,
            max_ms=max(diff) if complete else None,
        )
        for order in by_order:
            by_order[order][field] = _median([d for d, label in zip(diff, orders) if label == order])
    return dict(
        pair_count=len(pairs),
        pair_orders=orders,
        pair_deltas_ms=deltas,
        by_order=by_order,
        summary=summary,
    )


class Audit(g3_verify.Audit):
    version = "G31"

    def _summarize(self, cell):
        cell.update(summarize(self.records))
        labelled = [dict(t, mode=t["layout"]) for t in self.records]
        cell["step_timing"] = timing_pairs(labelled, baseline="C")

    def report(self):
        return dict(super().report(), contrast="Z-C")


def verify(out):
    return g3_verify.verify(out, audit_type=Audit)
