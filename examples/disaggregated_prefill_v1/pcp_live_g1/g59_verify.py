# SPDX-License-Identifier: Apache-2.0
"""Score fixed-shard retrieval and paired, client-visible latencies after warm-up."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import median

import g2_metrics
import g5_verify
import g59_inputs
from g1_verify import require
from g2_audit import compare_rows
from g2_verify import _read
from g5_plan import resolve, topology, trial_dir, trials
from g51_verify import _residency
from g55_verify import _operator_receipts
from g59_plan import ARMS

QUESTIONS = ("append", "reuse")
PAIRS = (
    ("native", "split"),
    ("native", "native_triton"),
    ("native", "triton"),
    ("native", "n6144"),
    ("native_triton", "triton"),
    ("triton", "n6144"),
    ("split", "triton"),
    ("split", "n6144"),
)
METRICS = ("bg_tpot_mean_ms", "bg_append_max_gap_ms", "bg_append_max_chunk_gap_ms", "append_ttft_ms", "mixed_ms")


def _observe(root, spec, pool, trial, residents, task):
    folder = trial_dir(root, trial)
    record, turns = g5_verify.verify_trial(root, spec, trial)
    _residency(folder, resolve(pool, trial, trial["suffix"]), residents)
    _operator_receipts(root, spec, trial, pool)
    require(not (folder / "g53-reuse.json").exists(), "Unexpected tensor capture in G5.9")
    metrics = g2_metrics.summarize([turns["append"], *turns["bg"]])
    require(metrics["all_cover_append"], "G5.9 streams must span the complete append TTFT")
    metrics["mixed_ms"] = _read(folder / "worker.json")["mixed_ms"]
    correct = {
        turn: g59_inputs.score(spec["model"], turns[turn]["output_ids"], task["answers"][turn]) for turn in QUESTIONS
    }
    # Even tokens generated after EOS are included in the next request's input.
    leaked = g59_inputs.contains_answer(spec["model"], turns["append"]["output_ids"], task["answers"]["reuse"])
    result = dict(
        index=trial["index"],
        correct=correct,
        reuse_leaked=leaked,
        single_token_chunks=metrics["all_single_token_chunks"],
        timing={key: metrics[key] for key in METRICS},
    )
    return result, record, turns


def _compare(left, right, *, match_tokens=False):
    a, record, x = left
    b, other, y = right
    require(record["vocab_size"] == other["vocab_size"], "Mismatched vocabularies")
    diff = compare_rows(x, y)
    if match_tokens:
        # A missing diagnostic digest cannot certify KV equality. Compare the actual histories instead.
        same_prefix = None
        matched = all(x["prime"][key] == y["prime"][key] for key in ("prompt_ids", "output_ids"))
        matched = matched and all(a["prompt_ids"] == b["prompt_ids"] for a, b in zip(x["bg"], y["bg"]))
    else:
        same_prefix = record["prefix_sha256"] is not None and record["prefix_sha256"] == other["prefix_sha256"]
        matched = same_prefix
    same_inputs = {turn: matched and x[turn]["prompt_ids"] == y[turn]["prompt_ids"] for turn in QUESTIONS}
    eligible = dict(
        append=same_inputs["append"], reuse=same_inputs["reuse"] and not (a["reuse_leaked"] or b["reuse_leaked"])
    )
    return dict(
        same_prefix=same_prefix,
        same_inputs=same_inputs,
        eligible=eligible,
        same_outputs=diff["same_outputs"],
        first_changes=[
            dict(turn=row["turn"], index=row["index"], position=row["position"])
            for row in diff["mismatches"]
            if row["field"] == "output_ids"
        ],
    )


def _case(root, spec, pool, group, residents):
    trial = group[0]
    task = g59_inputs.build(spec["model"], trial["seed"], trial["suffix"])
    data = {t["arm"]: _observe(root, spec, pool, t, residents, task) for t in group}
    require(set(data) == set(ARMS), "Incomplete G5.9 arm block")
    return dict(
        owner=trial["owner"],
        suffix=trial["suffix"],
        seed=trial["seed"],
        iteration=trial["iteration"],
        shard_order=list(pool.route(trial["owner"], trial["suffix"]).order),
        shards=task["shards"],
        arms={arm: row for arm, (row, _, _) in data.items()},
        comparisons={f"{a}_vs_{b}": _compare(data[a], data[b]) for a, b in PAIRS},
    )


def _timing(values):
    # Match trials first. A difference of medians would mix unrelated inputs.
    left, right = zip(*values) if values else ([], [])
    deltas = [y - x for x, y in values]
    return dict(
        n=len(values),
        left_median=median(left) if values else None,
        right_median=median(right) if values else None,
        median_delta=median(deltas) if values else None,
        faster=sum(d < 0 for d in deltas),
        slower=sum(d > 0 for d in deltas),
    )


def _paired(cases, a, b):
    rows = [(c["arms"][a], c["arms"][b], c["comparisons"][f"{a}_vs_{b}"]) for c in cases]
    quality = {}
    for turn in QUESTIONS:
        pairs = [(x["correct"][turn], y["correct"][turn]) for x, y, p in rows if p["eligible"][turn]]
        quality[turn] = dict(
            n=len(pairs),
            excluded=len(rows) - len(pairs),
            both_correct=sum(i and j for i, j in pairs),
            both_wrong=sum(not i and not j for i, j in pairs),
            lost=sum(i and not j for i, j in pairs),
            gained=sum(not i and j for i, j in pairs),
        )
    timings = {}
    for key in rows[0][0]["timing"]:
        turn = "reuse" if key.startswith("reuse_") or key in ("session_ms", "post_prime_ms") else "append"
        values = []
        for left, right, pair in rows:
            x, y = left["timing"][key], right["timing"][key]
            if pair["same_inputs"][turn] and x is not None and y is not None:
                values.append((x, y))
        timings[key] = _timing(values)
    return dict(quality=quality, timing=timings, output_mismatches=sum(not p["same_outputs"] for _, _, p in rows))


def _report(cases):
    by_length = {}
    for suffix in (2048, 4096):
        block = [c for c in cases if c["suffix"] == suffix]
        by_length[str(suffix)] = dict(
            cases=len(block),
            correct={arm: {q: sum(c["arms"][arm]["correct"][q] for c in block) for q in QUESTIONS} for arm in ARMS},
            pairs={f"{a}_vs_{b}": _paired(block, a, b) for a, b in PAIRS},
        )
    # Never infer quality from latency or a tie in the raw number of correct answers.
    review = set()
    compatible = True
    for case in cases:
        pairs = case["comparisons"]
        for key in ("native_triton_vs_triton", "triton_vs_n6144"):
            if not pairs[key]["same_outputs"] or not pairs[key]["same_prefix"]:
                review.add("candidate_trajectory_changed")
        for arm in ("native_triton", "triton", "n6144"):
            pair = pairs[f"native_vs_{arm}"]
            compatible &= pair["same_prefix"] and pair["same_outputs"]
            for q in QUESTIONS:
                if not pair["eligible"][q]:
                    review.add(f"{q}_not_comparable")
                elif case["arms"]["native"]["correct"][q] and not case["arms"][arm]["correct"][q]:
                    review.add(f"{q}_lost")
    for block in by_length.values():
        if not all(block["correct"]["native"].values()):
            review.add("no_correct_reference_for_length_or_turn")
    status = "G59_REVIEW" if review else "G59_PASS" if compatible else "G59_CANDIDATE"
    return dict(status=status, review_reasons=sorted(review), by_length=by_length, cases=cases)


def verify(root):
    spec = _read(root / "plan.json")
    require(spec.get("g59") is True, "Expected a G5.9 archive")
    sequence, pool = trials(spec), topology(spec)
    residents, cases = {}, []
    for start in range(0, len(sequence), len(ARMS)):
        group = sequence[start : start + len(ARMS)]
        case = _case(root, spec, pool, group, residents)
        if not group[0]["warmup"]:
            cases.append(case)
    require(len({pid for pid, _ in residents.values()}) == len(residents), "Duplicate G5.9 worker PID")
    return dict(
        devices=spec["devices"],
        trials=len(sequence),
        pcp_trials=sum(t["mode"] == "C" for t in sequence),
        warmup_trials=sum(t["warmup"] for t in sequence),
        measured_trials=len(cases) * len(ARMS),
        **_report(cases),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    report = verify(parser.parse_args().root)
    print(json.dumps(report, indent=2, allow_nan=False))
    raise SystemExit(0 if report["status"] == "G59_PASS" else 1)
