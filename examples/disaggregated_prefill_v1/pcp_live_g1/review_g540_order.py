# SPDX-License-Identifier: Apache-2.0
"""Compare two verified G5.40 summaries that reverse the trial order on the same inputs."""

import argparse
import json
import lzma
from pathlib import Path
from statistics import mean

import g540_stats as stats
from g1_verify import require
from g513_plan import ABBA, BAAB


def _inputs(case, slot):
    arm = case["arms"][slot]
    return (
        case["history_and_background_sha256"],
        arm["append_prompt_sha256"],
        arm["reuse_prompt_sha256"],
        sorted((s["device"], s["index"], s["prompt_sha256"]) for s in arm["helper_streams"]),
    )


def _select(report, owner_load, helper_load, tokens):
    rows = [
        row
        for row in report["cases"]
        if (row["background"], row["helper_load"], row["suffix"]) == (owner_load, helper_load, tokens)
    ]
    require(len(rows) == 6, f"Expected six cases for {owner_load}/{helper_load}/{tokens}")
    by_seed = {row["seed"]: row for row in rows}
    matched = report["by_background"][str(owner_load)]["matched_seeds"]
    require(len(by_seed) == 6 and sorted(by_seed) == sorted(matched), "Need all six matched inputs")
    for row in rows:
        observed = tuple(sorted(row["arms"], key=lambda slot: row["arms"][slot]["index"]))
        expected = ABBA if row["order"] == "ABBA" else BAAB
        require(observed == (*expected, "audit"), "Order label does not match trial indices")
    return by_seed


def compare(first, second, owner_load, helper_load, tokens):
    """Average the two orders per seed. Never count the repeated prompts as fresh seeds."""
    for report in (first, second):
        stats.review(report)
    return compare_reviewed(first, second, owner_load, helper_load, tokens)


def compare_reviewed(first, second, owner_load, helper_load, tokens):
    """Match one cell after both complete summaries have passed g540_stats.review."""
    for report in (first, second):
        require(not report["smoke"] and report.get("answer_reuse"), "Expected formal answer-reuse runs")
    for key in ("devices", "checkpoint", "budget", "memory", "max_model_len", "gpu_memory_utilization", "owner_loads"):
        require(first[key] == second[key], f"Deployment differs in {key}")
    left, right = (_select(r, owner_load, helper_load, tokens) for r in (first, second))
    require(left.keys() == right.keys(), "Seeds differ")
    streams = owner_load + 3 * helper_load
    rows = []
    for seed in sorted(left):
        cases = left[seed], right[seed]
        require({case["order"] for case in cases} == {"ABBA", "BAAB"}, f"Order not reversed for {seed}")
        ref = _inputs(left[seed], "native1")
        require(all(_inputs(case, slot) == ref for case in cases for slot in stats.SLOTS), f"Inputs differ for {seed}")
        local, pcp = (
            mean(
                stats._cost(case["arms"][f"{arm}{i}"], owner_load)["timing"]["all_streams"]
                for case in cases
                for i in stats.REPEATS
            )
            / streams
            for arm in ("native", "pcp")
        )
        rows.append(dict(seed=seed, first_order=left[seed]["order"], local_ms=local, pcp_ms=pcp, saved_ms=local - pcp))
    local = mean(row["local_ms"] for row in rows)
    pcp = mean(row["pcp_ms"] for row in rows)
    return dict(
        owner_load=owner_load,
        per_helper=helper_load,
        tokens=tokens,
        streams=streams,
        local_ms=local,
        pcp_ms=pcp,
        gain_pct=100 * (local - pcp) / local,
        positive_seeds=sum(row["saved_ms"] > 0 for row in rows),
        by_seed=rows,
    )


def _read(path):
    return json.loads(lzma.decompress(path.read_bytes()) if path.suffix == ".xz" else path.read_bytes())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("first", type=Path, help="First summary.json or complete .xz")
    parser.add_argument("second", type=Path, help="Reversed summary.json or complete .xz")
    parser.add_argument("--owner-load", type=int, required=True)
    parser.add_argument("--per-helper", type=int, required=True)
    parser.add_argument("--tokens", type=int, required=True)
    args = parser.parse_args()
    print(
        json.dumps(
            compare(_read(args.first), _read(args.second), args.owner_load, args.per_helper, args.tokens), indent=2
        )
    )
