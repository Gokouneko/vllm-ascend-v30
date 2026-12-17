# SPDX-License-Identifier: Apache-2.0
"""Audit G3.3 MLP replay and live restoration, without treating instrumented trials as timings."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import g3_verify
from g1_verify import LAYERS, require
from g3_accuracy import AccuracyAudit, check_vectors, compare_groups, compare_stream
from g33_plan import ARMS, INNER, REPLAYS, STAGES, rows

MLP = (*INNER, "mlp_out")


def _check(worker, summary):
    label, n = summary["g33_label"], summary["background"]
    require(worker["g33_label"] == label, "Wrong G3.3 decoder arm")
    trace = worker["g33"]
    half = summary["suffix"] // 2
    heights = rows(label, n, half)
    expected = dict(repeat=heights[0], short=n + half, padded=n + 2 * half, head=n + half // 2, decode=n)
    require(
        trace["mlp_rows"] == [heights] * LAYERS
        and all(type(v) is int for layer in trace["mlp_rows"] for v in layer)
        and trace["replay_rows"] == expected
        and all(type(v) is int for v in trace["replay_rows"].values()),
        "Wrong MLP execution or replay heights",
    )
    replay = trace["replay"]
    require(
        set(replay) == set(REPLAYS) and all(set(x) == set(MLP) for x in replay.values()),
        "Incomplete MLP replay evidence",
    )
    check_vectors(trace, n, (*STAGES, "history", "written"), [v for x in replay.values() for v in x.values()])
    return trace


def _first(a, b, i, j):
    return next((field for field in MLP if a[field][i] != b[field][j]), None)


def _replay_info(trace, slot):
    live, replay = trace["layers"][0], trace["replay"]

    def compare(a, b):
        changed = [_first(a, b, j, j) for j in range(len(trace["hidden"]))]
        return dict(
            changed_rows=sum(v is not None for v in changed), first_focus=changed[slot] if slot is not None else None
        )

    return dict(
        live_repeat=compare(live, replay["repeat"]),
        short_padded=compare(replay["short"], replay["padded"]),
        head_padded=compare(replay["head"], replay["padded"]),
        decode_padded=compare(replay["decode"], replay["padded"]),
    )


def _compare(left, right):
    result = compare_stream(left, right, STAGES)
    if "first_stage" not in result or (left["arm"], right["arm"]) != ("B1", "C"):
        return result
    x, y = left["trace"], right["trace"]
    i, j = left["info"]["slot"], right["info"]["slot"]
    native, split = x["layers"][0], y["layers"][0]

    def both(name, reference, slot):
        # Test both independent captures against the same reference row. A final token alone
        # cannot tell us whether the two live MLP calls took the same numerical path.
        return all(_first(t["replay"][name], reference, k, slot) is None for t, k in ((x, i), (y, j)))

    result["layer0"] = dict(
        same_mlp_input=native["mlp_in"][i] == split["mlp_in"][j],
        first_mlp_difference=_first(native, split, i, j),
        same_mlp_output=native["mlp_out"][i] == split["mlp_out"][j],
        short_matches_c=both("short", split, j),
        padded_matches_b1=both("padded", native, i),
        head_matches_b1=both("head", native, i),
        decode_matches_b1=both("decode", native, i),
    )
    return result


def _restoration(comparisons, label):
    # Keep M and S independent. A pre-injection branch in M must not invalidate an aligned B1/C/S triple.
    eligible = [g for g in comparisons if all(g[k]["excluded"] is None for k in ("B1-C", "B1-" + label, "C-" + label))]
    differing = [g for g in eligible if g["B1-C"]["first_output"] is not None]
    candidate = [g["B1-" + label] for g in differing]
    exact = [p for p in candidate if p["first_output"] is None and p["same_hidden"] and p["first_written"] is None]
    return dict(
        matched=len(eligible),
        b1_c_differ=len(differing),
        matches_b1_output=sum(p["first_output"] is None for p in candidate),
        matches_c_output=sum(g["C-" + label]["first_output"] is None for g in differing),
        matches_b1_output_hidden_kv=len(exact),
        matches_b1_all_stages=sum(p["first_stage"] is None for p in exact),
        first_remaining=Counter(
            f"{p['first_stage']['layer']}.{p['first_stage']['field']}" for p in candidate if p["first_stage"]
        ),
    )


def _background(records):
    """Use the same subset of streams across arms, including cases with no visible token change."""
    by_group = {}
    for r in records:
        if r["pair"]:
            by_group.setdefault(r["pair"], {})[r["arm"]] = r
    excluded = Counter()
    matched = []
    for group in by_group.values():
        for stream in range(len(group["B1"]["mixed"])):
            checks = {k: compare_stream(group["B1"], group[k], STAGES, stream) for k in ARMS[1:]}
            reasons = {p["excluded"] for p in checks.values() if p["excluded"]}
            if reasons:
                excluded["+".join(sorted(reasons))] += 1
            else:
                matched.append(checks)
    summary = dict(matched=len(matched), excluded=excluded)
    for label in ARMS[1:]:
        pairs = [row[label] for row in matched]
        state = [p for p in pairs if p["same_hidden"] and p["first_written"] is None]
        summary[label] = dict(
            matches_b1_output=sum(p["first_output"] is None for p in pairs),
            matches_b1_hidden_kv=len(state),
            matches_b1_output_hidden_kv=sum(p["first_output"] is None for p in state),
            first_stage=Counter(
                f"{p['first_stage']['layer']}.{p['first_stage']['field']}" for p in pairs if p["first_stage"]
            ),
        )
    return summary


def _diagnose(records):
    contrasts, groups = compare_groups(records, ARMS, _compare)
    comparisons = [g["comparisons"] for g in groups]
    paired = [g["B1-C"] for g in comparisons if g["B1-C"]["excluded"] is None]
    candidates = [
        pair["layer0"] for pair in paired if pair["layer0"]["same_mlp_input"] and not pair["layer0"]["same_mlp_output"]
    ]
    reproduced = [r for r in candidates if r["short_matches_c"] and r["padded_matches_b1"]]
    return dict(
        contrasts=contrasts,
        groups=groups,
        aligned_streams=_background(records),
        focus_summary=dict(
            matched=sum(g["matched"] for g in groups),
            b1_c_matched=len(paired),
            b1_c_differ=sum(g["first_output"] is not None for g in paired),
            layer0_equal_input_different_output=len(candidates),
            layer0_first=Counter(r["first_mlp_difference"] for r in candidates),
            layer0_replay_reproduced=len(reproduced),
            head_matches_b1=sum(r["head_matches_b1"] for r in reproduced),
            decode_matches_b1=sum(r["decode_matches_b1"] for r in reproduced),
            M=_restoration(comparisons, "M"),
            S=_restoration(comparisons, "S"),
        ),
    )


class Audit(AccuracyAudit):
    version = "G33"
    arms_per_group = len(ARMS)
    label_field = "g33_label"
    group_field = "groups_per_cell"
    check = staticmethod(_check)
    replay_info = staticmethod(_replay_info)
    diagnose = staticmethod(_diagnose)

    @staticmethod
    def heights(trace):
        return dict(d_mlp=trace["mlp_rows"][0], layer0_replay=trace["replay_rows"])


def verify(out):
    return g3_verify.verify(out, audit_type=Audit)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    result = verify(parser.parse_args().run_dir)
    print(json.dumps(result, indent=2, allow_nan=False))
    raise SystemExit(0 if result["status"] == "G33_PASS" else 1)
