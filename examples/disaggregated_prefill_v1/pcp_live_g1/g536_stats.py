# SPDX-License-Identifier: Apache-2.0
"""Match two verified G5.35 deployments by decoder, load and actual append input."""

from collections import Counter, defaultdict
from math import isfinite
from statistics import mean, median

import g534_stats as stats
from g1_verify import require

ARMS = {"A": (0, "native"), "B": (0, "pcp"), "C": (1, "native"), "D": (1, "pcp")}
CONTRASTS = ("B-A", "D-C", "C-A", "D-B")
INTERACTION = "(D-C)-(B-A)"


def _index(report):
    smoke = report["smoke"]
    cases = report["cases"]
    if smoke:
        require(len(cases) == 1 and cases[0]["background"] == 4 and cases[0]["suffix"] == 4096, "Invalid smoke case")
    else:
        stats._validate(cases)
    return {(c["background"], c["owner"], c["seed"]): c for c in cases}


def _exclusions(group):
    # Keep the same six timed-slot eligibility rule as the inner G5.35 reports.
    reasons = set()
    digests = defaultdict(set)
    for eager, graph in group:
        for name, case in (("eager", eager), ("graph", graph)):
            if not stats._matched(case):
                reasons.add(f"{name}_append_ineligible_or_changed")
            digests[name].add(case["arms"]["native1"]["append_prompt_sha256"])
        if eager["arms"]["native1"]["append_prompt_sha256"] != graph["arms"]["native1"]["append_prompt_sha256"]:
            reasons.add("cross_deployment_append_changed")
        if any(not pair["same_inputs"]["append"] for pair in graph.get("vs_eager", {}).values()):
            reasons.add("cross_deployment_inputs_changed")
    if any(len(values) != 1 for values in digests.values()):
        reasons.add("cross_owner_append_changed")
    return sorted(reasons)


def _metric(groups, key, total):
    # Both repetitions and every owner must contribute to each of the four means for a seed.
    centers, missing = [], []
    for seed, group in groups.items():
        values = {
            label: [pair[side]["arms"][f"{arm}{i}"]["timing"][key] for pair in group for i in stats.REPEATS]
            for label, (side, arm) in ARMS.items()
        }
        if any(None in xs for xs in values.values()):
            missing.append(seed)
            continue
        require(
            all(type(x) in (float, int) and isfinite(x) for xs in values.values() for x in xs),
            f"Invalid G5.36 {key}",
        )
        row = {label: mean(xs) for label, xs in values.items()}
        for contrast in CONTRASTS:
            later, base = contrast.split("-")
            row[contrast] = row[later] - row[base]
        row[INTERACTION] = row["D-C"] - row["B-A"]
        centers.append(row)

    def paired(name):
        diffs = [r[name] for r in centers]
        return dict(
            mean=mean(diffs) if diffs else None,
            median=median(diffs) if diffs else None,
            faster=sum(x < 0 for x in diffs),
            slower=sum(x > 0 for x in diffs),
        )

    return dict(
        n=len(centers),
        excluded=total - len(centers),
        missing_seeds=sorted(missing),
        mean_ms={k: mean(r[k] for r in centers) if centers else None for k in ARMS},
        delta_ms={name: paired(name) for name in (*CONTRASTS, INTERACTION)},
    )


def _scores(cases):
    # Reuse prompts depend on the previous answer. Only the within-deployment
    # comparisons contain the evidence to decide identical reuse inputs.
    comparisons = stats._quality(cases, set())
    scores = {}
    for turn in ("append", "reuse"):
        counts = Counter()
        for i in stats.REPEATS:
            counts.update(comparisons[f"native{i}_vs_pcp{i}"]["quality"][turn])
        scores[turn] = dict(counts)
    return scores


def _block(pairs):
    groups = defaultdict(list)
    for pair in pairs:
        groups[pair[0]["seed"]].append(pair)
    excluded = {str(seed): reasons for seed, group in groups.items() if (reasons := _exclusions(group))}
    matched = {seed: group for seed, group in groups.items() if str(seed) not in excluded}
    scores = {"B-A": _scores([a for a, _ in pairs]), "D-C": _scores([b for _, b in pairs])}
    if all("vs_eager" in graph for _, graph in pairs):
        for contrast, role in (("C-A", "native"), ("D-B", "pcp")):
            scores[contrast] = _cross_scores(pairs, role)
    return dict(
        matched_seeds=sorted(matched),
        excluded_seeds=excluded,
        timing={key: _metric(matched, key, len(groups)) for key in stats.METRICS},
        paired_scores=scores,
    )


def _cross_scores(pairs, role):
    counts = {}
    for turn in ("append", "reuse"):
        c = Counter(n=0, excluded=0, both_correct=0, both_wrong=0, lost=0, gained=0, changed=0)
        for eager, graph in pairs:
            for rep in stats.REPEATS:
                slot = f"{role}{rep}"
                pair = graph["vs_eager"][slot]
                if not pair["eligible"][turn]:
                    c["excluded"] += 1
                    continue
                c["n"] += 1
                left, right = (case["arms"][slot]["correct"][turn] for case in (eager, graph))
                if left == right:
                    c["both_correct" if left else "both_wrong"] += 1
                else:
                    c["lost" if left else "gained"] += 1
                c["changed"] += int(any(row["turn"] == turn for row in pair["first_changes"]))
        counts[turn] = dict(c)
    return counts


def summarize(eager, graph):
    """Estimate the extra PCP latency under graph replay relative to eager, per shared seed."""
    require(
        all(eager[key] == graph[key] for key in ("devices", "smoke", "checkpoint")),
        "Mismatched G5.36 deployments",
    )
    left, right = _index(eager), _index(graph)
    require(left.keys() == right.keys(), "Different G5.36 decoder, load or seed")
    by_load = defaultdict(list)
    for key, case in sorted(left.items()):
        other = right[key]
        require(all(case[k] == other[k] for k in ("iteration", "order")), "Different G5.36 timing order")
        by_load[case["background"]].append((case, other))
    result = {}
    for load, pairs in by_load.items():
        block = _block(pairs)
        block["by_owner"] = {
            str(owner): _block([pair for pair in pairs if pair[0]["owner"] == owner])
            for owner in sorted({a["owner"] for a, _ in pairs})
        }
        result[str(load)] = block
    return dict(
        arms=dict(A="eager_native", B="eager_pcp", C="graph_native", D="graph_pcp"),
        by_background=result,
    )
