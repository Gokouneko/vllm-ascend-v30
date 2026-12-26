# SPDX-License-Identifier: Apache-2.0
"""Offline policy comparisons on a balanced grid of paired measurements, never a serving rule."""

from statistics import mean, median

import g513_verify
from g1_verify import require
from g5_sweeps import LENGTHS, TRIGGER_LOADS

GUARDS = ("bg_tpot_mean_ms", "full_adjusted_tpot_ms", "bg_append_max_gap_ms")
COSTS = {"ready": "append_ttft_ms", "charged": "warm_plus_ttft_ms"}
METRICS = (*GUARDS, *COSTS.values(), "bg_event16_excess_ms")
FOLDS = range(1, 7)


def _threshold(train, cost):
    # A longer tested length must also pass. Missing or unmatched inputs cannot vote for PCP.
    threshold = None
    for length in reversed(LENGTHS):
        subset = [row["delta"] for row in train if row["suffix"] == length]
        if not subset or any(
            any(d[key] is None for d in subset) or median(d[key] for d in subset) >= 0 for key in (*GUARDS, cost)
        ):
            break
        threshold = length
    return threshold


def _fit(train, cost):
    return dict(
        length_only=_threshold(train, cost),
        by_load={str(n): _threshold([r for r in train if r["background"] == n], cost) for n in TRIGGER_LOADS},
    )


def _stats(rows, decisions):
    # Include the zero delta of local execution. Every policy gets exactly the same held-out inputs.
    stats = {}
    for key in METRICS:
        values = [r["delta"][key] * int(d) for r, d in zip(rows, decisions) if r["delta"][key] is not None]
        stats[key] = dict(
            n=len(values),
            mean_delta=mean(values) if values else None,
            median_delta=median(values) if values else None,
            faster=sum(v < 0 for v in values),
            slower=sum(v > 0 for v in values),
        )
    return stats


def _compare(held, by_load, length_only):
    # A change from PCP to local has the opposite sign of a change from local to PCP.
    diff = [int(b) - int(a) for b, a in zip(by_load, length_only)]

    def block(indices):
        changes = [diff[i] for i in indices]
        return dict(changed=sum(map(abs, changes)), timing=_stats([held[i] for i in indices], changes))

    return dict(
        overall=block(range(len(held))),
        by_fold={str(i): block([j for j, r in enumerate(held) if r["iteration"] == i]) for i in FOLDS},
        by_background={str(n): block([j for j, r in enumerate(held) if r["background"] == n]) for n in TRIGGER_LOADS},
    )


def _validate(rows, cost):
    # Hold both owners and all nine combinations of each seed out together.
    folds, held, length_only, by_load = [], [], [], []
    for iteration in FOLDS:
        fit = _fit([r for r in rows if r["iteration"] != iteration], cost)
        folds.append(dict(held_out=iteration, **fit))
        for row in rows:
            if row["iteration"] != iteration or any(row["delta"][k] is None for k in (*GUARDS, cost)):
                continue
            held.append(row)
            shared = fit["length_only"]
            specific = fit["by_load"][str(row["background"])]
            length_only.append(shared is not None and row["suffix"] >= shared)
            by_load.append(specific is not None and row["suffix"] >= specific)
    policies = {
        "off": [False] * len(held),
        **{f"from_{n}": [r["suffix"] >= n for r in held] for n in LENGTHS},
        "length_only": length_only,
        "by_load": by_load,
    }
    return dict(
        cost=cost,
        scored=len(held),
        excluded=len(rows) - len(held),
        fit_all=_fit(rows, cost),
        folds=folds,
        scores={name: dict(enabled=sum(choices), timing=_stats(held, choices)) for name, choices in policies.items()},
        by_load_minus_length_only=_compare(held, by_load, length_only),
    )


def evaluate(cases):
    rows = []
    for case in cases:
        # Reuse the same matching and repeat averaging as the per-cell report.
        delta = {key: g513_verify._timing([case], key)["median_delta"] for key in METRICS}
        rows.append(
            dict(iteration=case["iteration"], background=case["background"], suffix=case["suffix"], delta=delta)
        )
    require(all(sum(r["iteration"] == i for r in rows) == 18 for i in FOLDS), "Incomplete G5.31 folds")
    return dict(offline_only=True, guards=GUARDS, **{name: _validate(rows, cost) for name, cost in COSTS.items()})
