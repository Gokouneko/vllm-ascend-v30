# SPDX-License-Identifier: Apache-2.0
"""Matched G5.34 contrasts for local, prepared-local and prepared PCP4 decoding."""

from collections import Counter
from itertools import combinations
from math import isfinite
from statistics import mean, median

from g1_verify import require
from g534_plan import LOADS, ORDERS

ARMS = dict(A="native", B="warm", C="pcp")
CONTRASTS = (("A", "B"), ("B", "C"), ("A", "C"))
REPEATS = (1, 2)
SLOTS = tuple(f"{arm}{i}" for arm in ARMS.values() for i in REPEATS)
TIMED = (
    *((f"{a}1", f"{a}2") for a in ARMS.values()),
    *((f"{a}{i}", f"{b}{i}") for a, b in combinations(ARMS.values(), 2) for i in REPEATS),
)
PAIRS = (*TIMED, ("audit", "pcp1"), ("audit", "pcp2"))
TPOT, PRE, ADJUSTED = "bg_tpot_mean_ms", "bg_pre16_ms", "full_adjusted_tpot_ms"
METRICS = (TPOT, PRE, ADJUSTED, "bg_peak_mean_ms", "bg_post_mean_ms", "append_ttft_ms", "warm_plus_ttft_ms")


def _validate(cases):
    owners = sorted({c["owner"] for c in cases})
    seeds = {(c["iteration"], c["seed"]) for c in cases}
    require(
        len(owners) == 2
        and len(seeds) == len({s for _, s in seeds}) == 6
        and {i for i, _ in seeds} == set(range(1, 7))
        and all(c["suffix"] == 4096 and c["background"] in LOADS for c in cases),
        "Expected six shared G5.34 inputs at 4096 tokens",
    )
    for case in cases:
        require(
            set(case["arms"]) == {*SLOTS, "audit"} and set(case["comparisons"]) == {f"{a}_vs_{b}" for a, b in PAIRS},
            "Incomplete G5.34 comparisons",
        )
    for load in LOADS:
        for owner in owners:
            rows = [c for c in cases if c["background"] == load and c["owner"] == owner]
            require(
                Counter((c["iteration"], c["seed"]) for c in rows) == Counter(seeds)
                and Counter(c["order"] for c in rows) == Counter(ORDERS.values()),
                "Missing or unbalanced G5.34 timing block",
            )
    return owners


def _matched(case):
    # An audit verifies outputs independently. Its latency never enters a contrast.
    pairs = (case["comparisons"][f"{a}_vs_{b}"] for a, b in TIMED)
    digests = [case["arms"][slot]["append_prompt_sha256"] for slot in SLOTS]
    return (
        all(digests)
        and len(set(digests)) == 1
        and all(p["same_inputs"]["append"] and p["eligible"]["append"] for p in pairs)
    )


def _values(group, metric):
    """Return one row per seed. Average absolute repeat gaps before combining owners."""
    slots = {k: [] for k in ARMS}
    for case in group:
        for k, arm in ARMS.items():
            pair = tuple(case["arms"][f"{arm}{i}"]["timing"][metric] for i in REPEATS)
            if None in pair:
                return None
            require(all(type(x) in (int, float) and isfinite(x) for x in pair), f"Invalid G5.34 {metric}")
            slots[k].append(pair)
    return slots


def _metric(values, total):
    # Each arm has two mirrored observations per owner. Never subtract marginal medians.
    centers = [{k: mean(map(mean, v[k])) for k in ARMS} for v in values]
    delta = {}
    for a, b in CONTRASTS:
        diffs = [r[b] - r[a] for r in centers]
        # The pooled win requires both repeats to improve on each owner.
        twice = sum(all(y < x for left, right in zip(v[a], v[b]) for x, y in zip(left, right)) for v in values)
        delta[f"{b}-{a}"] = dict(
            mean=mean(diffs) if diffs else None,
            median=median(diffs) if diffs else None,
            faster=sum(d < 0 for d in diffs),
            slower=sum(d > 0 for d in diffs),
            faster_twice=twice,
        )
    return dict(
        n=len(values),
        excluded=total - len(values),
        mean_ms={k: mean(r[k] for r in centers) if centers else None for k in ARMS},
        median_ms={k: median(r[k] for r in centers) if centers else None for k in ARMS},
        repeat_abs_median_ms={
            k: median(mean(abs(x - y) for x, y in v[k]) for v in values) if values else None for k in ARMS
        },
        delta_ms=delta,
    )


def _timing(rows):
    groups = {c["seed"]: [] for c in rows}
    for case in rows:
        groups[case["seed"]].append(case)
    series = {k: {} for k in METRICS}
    mismatched, cross_owner = [], []
    for seed, group in groups.items():
        if not all(map(_matched, group)):
            mismatched.append(seed)
            continue
        if len({c["arms"]["native1"]["append_prompt_sha256"] for c in group}) != 1:
            cross_owner.append(seed)
            continue
        for key in METRICS:
            values = _values(group, key)
            if values is not None:
                series[key][seed] = values
    timing = {k: _metric(v.values(), len(groups)) for k, v in series.items()}
    # B and C have both prepared the prefix before send. Keep the same seeds for
    # pre-send, full TPOT and within-trial TPOT minus the pre-send baseline.
    common = series[PRE].keys() & series[TPOT].keys() & series[ADJUSTED].keys()
    control = {k: _metric([series[k][s] for s in common], len(groups)) for k in (PRE, TPOT, ADJUSTED)}
    return dict(
        cases=len(rows),
        mismatched_seeds=sorted(mismatched),
        cross_owner_mismatch_seeds=sorted(cross_owner),
        timing=timing,
        negative_control=dict(
            n=len(common),
            excluded=len(groups) - len(common),
            pre16_delta_ms=control[PRE]["delta_ms"]["C-B"],
            tpot_delta_ms=control[TPOT]["delta_ms"]["C-B"],
            adjusted_delta_ms=control[ADJUSTED]["delta_ms"]["C-B"],
            repeat_abs_median_ms=control[PRE]["repeat_abs_median_ms"],
        ),
    )


def _quality(rows, reasons):
    """Inspect all comparisons, including disqualified timings and the independent audit."""
    result = {}
    outcomes = {
        (True, True): "both_correct",
        (False, False): "both_wrong",
        (True, False): "lost",
        (False, True): "gained",
    }
    for a, b in PAIRS:
        key = f"{a}_vs_{b}"
        counts = Counter()
        quality = {}
        for turn in ("append", "reuse"):
            score = Counter(n=0, excluded=0, both_correct=0, both_wrong=0, lost=0, gained=0)
            for case in rows:
                pair = case["comparisons"][key]
                x, y = (case["arms"][s] for s in (a, b))
                if not pair["same_inputs"][turn]:
                    reasons.add(f"{key}_{turn}_different_inputs")
                leaked = turn == "reuse" and (x["reuse_leaked"] or y["reuse_leaked"])
                if leaked:
                    reasons.add(f"{key}_reuse_leaked")
                if leaked or not pair["same_inputs"][turn] or not pair["eligible"][turn]:
                    score["excluded"] += 1
                    continue
                left, right = x["correct"][turn], y["correct"][turn]
                score["n"] += 1
                score[outcomes[left, right]] += 1
            for reason in ("lost", "both_wrong", "gained", "excluded"):
                if score[reason]:
                    reasons.add(f"{key}_{turn}_{reason}")
            if not score["both_correct"] + score["lost"]:
                reasons.add(f"{key}_{turn}_no_correct_reference")
            quality[turn] = dict(score)
        for case in rows:
            pair = case["comparisons"][key]
            if not pair["same_outputs"]:
                reasons.add(f"{key}_trajectory_changed")
                counts["output_mismatches"] += 1
                counts.update({d["turn"] for d in pair["first_changes"]})
        result[key] = dict(quality=quality, output_mismatches=counts.pop("output_mismatches", 0), changed=dict(counts))
    return result


def summarize(cases, label="G534"):
    owners = _validate(cases)
    by_background, reasons = {}, {"diagnostic_only"}
    for load in LOADS:
        rows = [c for c in cases if c["background"] == load]
        block = _timing(rows)
        block["by_owner"] = {str(d): _timing([c for c in rows if c["owner"] == d]) for d in owners}
        issues = set()
        block["pairs"] = _quality(rows, issues)
        if block["mismatched_seeds"]:
            issues.add("different_timing_inputs")
        if block["cross_owner_mismatch_seeds"]:
            issues.add("cross_owner_append_prompt_changed")
        issues.update(f"{k}_excluded" for k, v in block["timing"].items() if v["excluded"])
        reasons.update(f"bg{load}_{reason}" for reason in issues)
        by_background[str(load)] = block
    return dict(
        status=f"{label}_REVIEW", review_reasons=sorted(reasons), arms=ARMS, by_background=by_background, cases=cases
    )
