# SPDX-License-Identifier: Apache-2.0
"""Compact a G4B report for transfer without the full trace or its per-operator replay tables."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

CONTROLS = ("paired", "native_repeat", "candidate_repeat")


def _keep(data, *keys):
    return {key: data[key] for key in keys if key in data}


def _append(data):
    result = _keep(data, "complete_match")
    for name in CONTROLS:
        if name not in data:
            continue
        row = data[name]
        counts = _keep(row, "comparisons", "aligned", "matched")
        differences = []
        output_changes = reuse_changes = reuse_excluded = 0
        for event in row.get("differences", []):
            diff = _keep(event, "pairs", "excluded")
            kv = {key: layer for key, layer in event.get("first_kv_layer", {}).items() if layer is not None}
            if kv:
                diff["first_kv_layer"] = kv
            if event.get("last_hidden_changed"):
                diff["last_hidden_changed"] = True
            for field in ("first_output", "first_reuse_output"):
                if event.get(field) is not None:
                    diff[field] = event[field]
            output_changes += "first_output" in diff
            reuse_changes += "first_reuse_output" in diff
            reuse_excluded += diff.get("first_reuse_output") == "different_input"
            differences.append(diff)
        if "aligned" in row:
            counts.update(output_matched=row["aligned"] - output_changes, reuse_matched=row["aligned"] - reuse_changes)
            if reuse_excluded:
                counts["reuse_excluded"] = reuse_excluded
        if differences:
            counts["differences"] = differences
        result[name] = counts
    return result


def _projections(data):
    result = _keep(data, "complete_match")
    for name in CONTROLS:
        if name not in data:
            continue
        row = data[name]
        # Per-pair K/V layers and last hidden differences are already in the append section.
        summary = {}
        for side in ("D", "H"):
            shard = row.get(side, {})
            if name == "paired" or shard.get("first_observed"):
                summary[side] = _keep(shard, "matched", "first_observed")
                if shard.get("first_stage"):
                    summary[side].update(_keep(shard, "first_stage"))
        if summary:
            result[name] = summary
    return result


def _decode(trace):
    result = _keep(
        trace, "aligned", "same_output", "same_hidden_kv", "same_output_hidden_kv", "same_all_stages", "unstable_repeat"
    )
    if trace.get("pair_exclusions"):
        result["pair_exclusions"] = trace["pair_exclusions"]
    diagnosis = trace.get("diagnosis", {})
    result.update(_keep(diagnosis, "aligned_by_stream", "repeatable_differences"))
    if any(diagnosis.get("changed_by_stream", [])):
        result["changed_by_stream"] = diagnosis["changed_by_stream"]
    for name in (*CONTROLS, "other_pair_controls"):
        if name not in diagnosis:
            continue
        row = diagnosis[name]
        stats = _keep(row, "comparisons", "aligned", "changed")
        for key in (
            "excluded",
            "missing_streams",
            "output_changed",
            "state_changed",
            "later_changed",
            "later_unavailable",
            "first_stage",
        ):
            if row.get(key):
                stats[key] = row[key]
        result[name] = stats
    # No aligned sample must not be reported as a successful comparison.
    paired = result.get("paired", {})
    result["aligned_change"] = bool(paired["changed"]) if paired.get("aligned") and "changed" in paired else None
    return result


def _branches(details):
    # Count each stream's first differing token once. Timing of client receipt and the model
    # output position are distinct and can give different answers for the same event.
    timing, positions, exclusions = Counter(), Counter(), Counter()
    target, examples = [], []
    for detail in details:
        if detail.get("target_changed"):
            target.append(detail["pair"])
        for event in detail.get("background", []):
            left, right = event["received_before_send"]
            timing[("neither", "native", "candidate", "both")[int(left) + 2 * int(right)]] += 1
            positions["/".join(event["vs_mixed"])] += 1
            exclusions[event.get("trace_exclusion", "unknown") or "aligned"] += 1
            if not (left and right) and len(examples) < 2:
                examples.append(
                    dict(
                        pair=detail["pair"],
                        **_keep(
                            event,
                            "stream",
                            "first_output",
                            "before_send",
                            "mixed_positions",
                            "trace_exclusion",
                        ),
                    )
                )
    result = dict(changed=sum(timing.values()))
    if timing:
        result.update(received_before_send=timing, vs_mixed=positions, alignment=exclusions)
    if target:
        result["target_changed_pairs"] = target
    if examples:
        result["examples"] = examples
    return result


def _comparison(record):
    result = _keep(record, "status", "review_reasons")
    if "append" in record:
        result["append"] = _append(record["append"])
    if "projections" in record:
        result["projections"] = _projections(record["projections"])
    if "trace" in record:
        trace = record["trace"]
        result["decode"] = _decode(trace)
        review = trace.get("position_review", {})
        if "details" in review:
            result["branches"] = _branches(review["details"])
        if trace.get("focus"):
            details = {row["pair"]: row.get("focus", {}) for row in review.get("details", [])}
            focus = []
            for row in trace["focus"]:
                info = _keep(row, "pair", "excluded", "first_output", "first_later_hidden")
                tail = details.get(row["pair"], {}).get("common_tail")
                if tail:
                    info["tail"] = _keep(tail, "status", "mixed_positions", "compared", "first_hidden")
                focus.append(info)
            result["focus"] = focus
    return result


def compact(report):
    """Keep verdicts, selection and error evidence. Accept both in-memory and saved reports."""
    result = _keep(
        report,
        "status",
        "stage",
        "error",
        "errors",
        "diagnostics",
        "trials_completed",
        "runner_order_trials",
        "lengths",
        "backgrounds",
        "bg_output",
        "groups_per_cell",
        "accuracy_only",
        "by_arm",
    )
    if "link" in report:
        result["link"] = _keep(report["link"], "calls", "splits", "prefix_transfers", "d_tx_bytes", "d_rx_bytes")
    if "cells" in report:
        result["cells"] = []
        for cell in report["cells"]:
            row = _keep(cell, "cell", "suffix", "background", "original", "status", "selection")
            row["comparisons"] = {k: _comparison(v) for k, v in cell.get("comparisons", {}).items()}
            result["cells"].append(row)
    # Counters and tuples from the live audit use the same plain JSON types as a file re-read.
    return json.loads(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    data = json.loads(parser.parse_args().report.read_text(encoding="utf-8"))
    print(json.dumps(compact(data), allow_nan=False, ensure_ascii=False, separators=(",", ":")))
