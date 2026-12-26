# SPDX-License-Identifier: Apache-2.0
"""Measure one logical append, including every decode interval affected by its physical steps."""

from __future__ import annotations

import g2_metrics
import g59_inputs
import g59_verify
import g519_tokens
import review_g510
from g1_verify import require
from g516_window import window_metrics


def measure(spec, trial, record, turns, evidence, task):
    client = g2_metrics.summarize([turns["append"], *turns["bg"]])
    require(client["all_cover_append"], "Background ended during the scheduled append")
    steps = evidence["steps"]
    timing = {k: client[k] for k in g59_verify.METRICS if k != "mixed_ms"}
    timing.update(review_g510.decompose(turns))
    timing.update(window_metrics(turns))
    timing.update(evidence["prefix"])
    for key in ("mixed_ms", "exchange_ms", "kv_exchange_ms"):
        timing[key] = sum(s[key] for s in steps)
    # Splitting a request can reduce the largest pause but insert several slower gaps.
    pre = timing["bg_pre16_ms"]
    gaps = [s["mean_gap_ms"] for s in steps]
    aligned = None not in gaps
    excess = sum(gaps) - len(steps) * pre if aligned and pre is not None else None
    timing.update(
        max_step_ms=max(s["mixed_ms"] for s in steps),
        mixed_gap_total_ms=sum(gaps) if aligned else None,
        mixed_gap_excess_ms=excess,
        mixed_tpot_excess_ms=excess / (spec["bg_output"] - 1) if excess is not None else None,
        full_adjusted_tpot_ms=timing["bg_tpot_mean_ms"] - pre if pre is not None else None,
        prefix_budget_ms=timing["append_ttft_ms"] + (0 if trial["prefix_phase"] == "append" else timing["warm_ms"]),
        session_ms=(turns["reuse"]["done_ns"] - turns["prime"]["send_ns"]) / 1e6,
    )
    answers = task["answers"]
    return dict(
        index=trial["index"],
        width=record["width"],
        prefix_phase=trial["prefix_phase"],
        prefix_audit=trial["prefix_audit"],
        checked_tensors=record["checked_tensors"],
        reuse_hit=record["reuse_hit"],
        timing=timing,
        steps=steps,
        aligned_streams=evidence["aligned"],
        transport=evidence["transport"],
        correct={k: g59_inputs.score(spec["model"], turns[k]["output_ids"], answers[k]) for k in answers},
        reuse_leaked=g59_inputs.contains_answer(spec["model"], turns["append"]["output_ids"], answers["reuse"]),
    )


def _when(arm, stream, index):
    starts = arm[3][stream]
    count = len(arm[0]["steps"])
    states = {"before" if index < s else "at" if index < s + count else "after" for s in starts}
    return states.pop() if len(states) == 1 else "ambiguous"


def compare(left, right, model, task):
    pair = g59_verify._compare(left[:3], right[:3], match_tokens=True)
    pair["background_changes"] = []
    for diff in pair["first_changes"]:
        if diff["turn"] != "bg":
            continue
        stream, index = diff["index"], diff["position"]
        a, b = (_when(arm, stream, index) for arm in (left, right))
        pair["background_changes"].append(
            dict(
                stream=stream,
                first=index,
                left=a,
                right=b,
                relation=a if a == b else "ambiguous",
                left_starts=left[3][stream],
                right_starts=right[3][stream],
            )
        )
    if not pair["same_outputs"]:
        x, y = left[2], right[2]
        if x["prime"]["output_ids"] != y["prime"]["output_ids"]:
            pair["prime_changed"] = True
        else:
            pair["changes"] = g519_tokens.compare(x, y, pair, g59_inputs._tokenizer(model), task["answers"])["changes"]
    return pair
