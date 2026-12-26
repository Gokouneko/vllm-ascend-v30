# SPDX-License-Identifier: Apache-2.0
"""Review an already verified G5.26 or G5.27 summary, including disjoint costs and background divergences."""

import argparse
import json
import lzma
from math import isclose
from pathlib import Path
from statistics import mean, median


def _check(ok):
    if not ok:
        raise ValueError("Inconsistent G5.26 or G5.27 data or unmatched schedules")


def _values(arm, steps):
    t = arm["timing"]
    _check(len(arm["steps"]) == steps and arm["reuse_hit"] == 16384)
    _check(arm["prefix_phase"] == "prime" and arm["width"] == 4)
    mixed, exchange, ttft = t["mixed_ms"], t["exchange_ms"], t["append_ttft_ms"]
    _check(0 <= t["kv_exchange_ms"] <= exchange <= mixed <= ttft)
    for key in ("mixed_ms", "exchange_ms", "kv_exchange_ms"):
        _check(isclose(t[key], sum(s[key] for s in arm["steps"])))
    raw, base = t["bg_tpot_mean_ms"], t["bg_pre16_ms"]
    _check(isclose(raw - base, t["full_adjusted_tpot_ms"], abs_tol=1e-9))
    gaps = [s["mean_gap_ms"] for s in arm["steps"]]
    if arm["aligned_streams"] == 16:
        _check(None not in gaps and isclose(sum(gaps) - steps * base, t["mixed_gap_excess_ms"], abs_tol=1e-9))
    else:
        _check(t["mixed_gap_excess_ms"] is None)
    return dict(
        bg_append_max_gap_ms=t["bg_append_max_gap_ms"],
        append_ttft_ms=ttft,
        exchange_ms=exchange,
        kv_exchange_ms=t["kv_exchange_ms"],
        mixed_excluding_exchange_ms=mixed - exchange,
        outside_mixed_ms=ttft - mixed,
        bg_tpot_mean_ms=raw,
        bg_pre16_ms=base,
        full_adjusted_tpot_ms=raw - base,
        mixed_gap_excess_ms=t["mixed_gap_excess_ms"],
    )


def _stats(groups):
    # Each group is two mirrored repeats. Keep both, or drop the whole input for this metric.
    valid = [g for g in groups if None not in g]
    if not valid:
        return dict(n=0, median_delta=None, mean_delta=None, faster_twice=0, faster_runs=0)
    values = [mean(g) for g in valid]
    return dict(
        n=len(valid),
        median_delta=median(values),
        mean_delta=mean(values),
        faster_twice=sum(max(g) < 0 for g in valid),
        faster_runs=sum(v < 0 for g in valid for v in g),
    )


def _divergences(row, deployment):
    for name, pair in row["comparisons"].items():
        if "early" not in name and not name.startswith("native"):
            continue
        # Each schedule stores details on the comparison itself. Older top-level output_details are not used.
        details = {(x["turn"], x["index"]): x for x in pair.get("changes", [])}
        for bg in pair["background_changes"]:
            diff = details.get(("bg", bg["stream"]))
            # A changed prime has no token-level edit count. Keep the observed first position.
            _check(pair.get("prime_changed") if diff is None else diff["first"] == bg["first"])
            # Keep every change at a mixed step and follow the G5.25 flow even after the mixed step.
            if "at" in (bg["left"], bg["right"]) or (row["seed"], bg["stream"]) == (19891, 8):
                yield dict(
                    deployment=deployment,
                    owner=row["owner"],
                    seed=row["seed"],
                    comparison=name,
                    different=diff["different"] if diff else None,
                    **bg,
                )


def review(summary):
    label, _, status = summary["status"].partition("_")
    _check(label in ("G526", "G527") and status in ("PASS", "CANDIDATE", "REVIEW"))
    chunks = 2 if label == "G527" else 4
    _check(summary["trials"] == 214 and summary["delta"] == "chunked_minus_single")
    stages = summary["deployments"]
    single, chunked = (stages[k]["cases"] for k in ("single", "chunked"))
    paired = summary["paired"]
    _check(len(single) == len(chunked) == len(paired) == 12)
    _check(len({(row["owner"], row["seed"]) for row in paired}) == 12)
    groups, gaps, changes = [], [], []
    for a, b, pair in zip(single, chunked, paired):
        _check(all(a[k] == b[k] == pair[k] for k in ("owner", "seed")))
        _check(a["order"] == b["order"] and a["suffix"] == b["suffix"] == 8192)
        for name, row in (("single", a), ("chunked", b), ("paired", pair)):
            changes.extend(_divergences(row, name))
        sides = []
        for row, n in ((a, 1), (b, chunks)):
            _check(row["comparisons"]["early1_vs_early2"]["same_inputs"]["append"])
            sides.append([_values(row["arms"][slot], n) for slot in ("early1", "early2")])
        _check(all(pair["comparisons"][slot]["same_inputs"]["append"] for slot in ("early1", "early2")))
        group = {}
        for key in sides[0][0]:
            group[key] = [None if None in (x[key], y[key]) else y[key] - x[key] for x, y in zip(*sides)]
        groups.append(group)
        if None not in group["mixed_gap_excess_ms"]:
            # Use this deployment's baseline for all gaps. The single-step excess is the budget.
            base = mean(t["bg_pre16_ms"] for t in sides[1])
            gaps.append([base + mean(t["mixed_gap_excess_ms"] for t in side) / chunks for side in sides])
    stats = {k: _stats([g[k] for g in groups]) for k in groups[0]}
    for key, value in stats.items():
        if key in summary["timing"]["early"]:
            expected = summary["timing"]["early"][key]
            _check(value["n"] == expected["n"] and value["faster_twice"] == expected["faster_twice"])
            if value["n"]:
                _check(isclose(value["median_delta"], expected["median_delta"], abs_tol=1e-9))
    return dict(
        deployment_order=summary["deployment_order"],
        early_chunked_minus_single=stats,
        aligned_groups=len(gaps),
        break_even_gap_ms=median(g[0] for g in gaps) if gaps else None,
        actual_gap_ms=median(g[1] for g in gaps) if gaps else None,
        extra_per_step_ms=median(y - x for x, y in gaps) if gaps else None,
        background_focus=changes,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("summary", type=Path, help="Uncompressed JSON or complete .json.xz file")
    path = parser.parse_args().summary
    with (lzma.open if path.suffix == ".xz" else open)(path, "rt", encoding="utf-8") as source:
        print(json.dumps(review(json.load(source)), indent=2, allow_nan=False))
