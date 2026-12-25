# SPDX-License-Identifier: Apache-2.0
"""Compare mirrored KV collectives with each other and with local decoding."""

from __future__ import annotations

import argparse
import json
from itertools import combinations
from pathlib import Path

import g59_verify
from g1_verify import require
from g513_verify import _timing, verify_repeats
from g516_verify import _observe
from g517_plan import METHODS, ORDERS

CONTRASTS = tuple(combinations(METHODS, 2))
REPEATS = tuple((f"{method}1", f"{method}2") for method in METHODS)
PAIRS = (
    *REPEATS,
    *((f"{a}{i}", f"{b}{i}") for a, b in CONTRASTS for i in (1, 2)),
    ("audit", "gather1"),
    ("audit", "gather2"),
)
KEY_METRICS = (
    "warm_ms",
    "kv_exchange_ms",
    "exchange_ms",
    "mixed_ms",
    "bg_append_max_gap_ms",
    "append_ttft_ms",
    "bg_event16_excess_ms",
    "bg_tpot_mean_ms",
    "session_ms",
)


def _timings(rows, metrics, contrasts):
    return {f"{a}_vs_{b}": {key: _timing(rows, key, a, b) for key in metrics} for a, b in contrasts}


def _report(cases, label):
    return summarize_three(cases, label, METHODS, ORDERS, PAIRS, "collective_trajectory_changed")


def _owner_blocks(cases, label, orders, contrasts, metrics):
    by_owner = {}
    for owner in sorted({case["owner"] for case in cases}):
        rows = [case for case in cases if case["owner"] == owner]
        require(len(rows) == 6 and {r["order"] for r in rows} == set(orders.values()), f"Unbalanced {label} order")
        by_owner[str(owner)] = dict(cases=len(rows), timing=_timings(rows, metrics, contrasts))
    return by_owner


def summarize_three(cases, label, methods, orders, pairs, change_reason, *, lengths=(2048, 4096), owner_metrics=None):
    contrasts = tuple(combinations(methods, 2))
    by_length, review = {}, set()
    compatible = True
    repeat_keys = {f"{name}1_vs_{name}2" for name in methods}
    for suffix in lengths:
        rows = [case for case in cases if case["suffix"] == suffix]
        require(len(rows) == 12, f"Incomplete {label} length")
        metrics = rows[0]["arms"]["native1"]["timing"]
        block = dict(cases=len(rows), timing=_timings(rows, metrics, contrasts), pairs={})
        if owner_metrics is not None:
            block["by_owner"] = _owner_blocks(rows, label, orders, contrasts, owner_metrics)
        for a, b in pairs:
            key = f"{a}_vs_{b}"
            pair = g59_verify._paired(rows, a, b)
            # Each timing estimate uses both repeats. Single pairs are for correctness only.
            pair.pop("timing")
            block["pairs"][key] = pair
            for turn, quality in pair["quality"].items():
                if quality["lost"]:
                    review.add(f"{key}_{turn}_lost")
                if not quality["both_correct"] + quality["lost"]:
                    review.add(f"{key}_{turn}_no_correct_reference")
        by_length[str(suffix)] = block
    for case in cases:
        for key, pair in case["comparisons"].items():
            if not all(pair["same_inputs"].values()):
                review.add("different_inputs")
            if not pair["same_outputs"]:
                compatible = False
                if key.startswith("audit_"):
                    review.add("audit_trajectory_changed")
                elif key in repeat_keys:
                    review.add("repeat_trajectory_changed")
                elif key.startswith(methods[1]):
                    review.add(change_reason)
    status = "REVIEW" if review else "PASS" if compatible else "CANDIDATE"
    return dict(
        status=f"{label}_{status}",
        review_reasons=sorted(review),
        by_length=by_length,
        **({"by_owner": _owner_blocks(cases, label, orders, contrasts, KEY_METRICS)} if owner_metrics is None else {}),
        cases=cases,
    )


def verify(root):
    return verify_repeats(root, "G517", _observe, orders=ORDERS, pairs=PAIRS, summarize=_report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    report = verify(parser.parse_args().root)
    print(json.dumps(report, separators=(",", ":"), allow_nan=False))
    raise SystemExit(0 if report["status"] == "G517_PASS" else 1)
