# SPDX-License-Identifier: Apache-2.0
"""Verify G3.2 receipts and separate matched decode histories from pre-existing divergence."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import g3_verify
from g1_verify import LAYERS, require
from g3_accuracy import AccuracyAudit, check_vectors, compare_groups, compare_stream
from g32_plan import ARMS, REPLAYS, STAGES

FIELDS = (*STAGES, "history", "written")


def _check(worker, summary):
    label = summary["g32_label"]
    require(worker["g32_label"] == label, "Wrong G3.2 decoder arm")
    n = summary["background"]
    trace = worker["g32"]
    rows = n + (summary["suffix"] // 2 if label == "C" else summary["suffix"])
    require(
        trace["o_rows"] == [rows] * LAYERS
        and all(type(x) is int for x in trace["o_rows"])
        and len(trace["layers"]) == LAYERS
        and set(trace["replay"]) == set(REPLAYS),
        "Incomplete G3.2 trace or incorrect projection height",
    )
    check_vectors(trace, n, FIELDS, trace["replay"].values())
    return trace


def _replay_info(trace, slot):
    live = trace["layers"][0]["o_out"]
    replay = trace["replay"]

    def compare(left, right):
        return dict(
            changed_rows=sum(a != b for a, b in zip(left, right)),
            focus_changed=left[slot] != right[slot] if slot is not None else None,
        )

    return dict(
        live_repeat=compare(live, replay["repeat"]),
        short_padded=compare(replay["short"], replay["padded"]),
        live_padded=compare(live, replay["padded"]),
        live_short=compare(live, replay["short"]),
    )


def _compare(left, right):
    result = compare_stream(left, right, STAGES)
    if "first_stage" in result and left["arm"] == "B1" and right["arm"] == "C":
        x, y = left["trace"], right["trace"]
        i, j = left["info"]["slot"], right["info"]["slot"]
        native, split = x["layers"][0], y["layers"][0]
        result["layer0"] = dict(
            same_o_input=native["o_in"][i] == split["o_in"][j],
            same_o_output=native["o_out"][i] == split["o_out"][j],
            c_short_matches_c=y["replay"]["short"][j] == split["o_out"][j],
            c_padded_matches_b1=y["replay"]["padded"][j] == native["o_out"][i],
            b1_short_matches_c=x["replay"]["short"][i] == split["o_out"][j],
            b1_padded_matches_b1=x["replay"]["padded"][i] == native["o_out"][i],
        )
    return result


def _diagnose(records):
    contrasts, groups = compare_groups(records, ARMS, _compare)
    matched = [g["comparisons"] for g in groups if g["matched"]]
    divergent = [g for g in matched if g["B1-C"]["first_output"] is not None]
    # A shifted O injection does not invalidate the B1/C two-way same-input control.
    paired = [g["comparisons"]["B1-C"] for g in groups if not g["comparisons"]["B1-C"]["excluded"]]
    candidates = [p["layer0"] for p in paired if p["layer0"]["same_o_input"] and not p["layer0"]["same_o_output"]]
    summary = dict(
        b1_c_matched=len(paired),
        layer0_equal_input_different_output=len(candidates),
        layer0_replay_reproduced=sum(
            t["c_short_matches_c"]
            and t["c_padded_matches_b1"]
            and t["b1_short_matches_c"]
            and t["b1_padded_matches_b1"]
            for t in candidates
        ),
        matched=len(matched),
        b1_c_differ=len(divergent),
        o_matches_b1=sum(g["B1-O"]["first_output"] is None for g in divergent),
        o_matches_c=sum(g["C-O"]["first_output"] is None for g in divergent),
        o_matches_b1_hidden_and_kv=sum(
            g["B1-O"]["same_hidden"] and g["B1-O"]["first_written"] is None for g in divergent
        ),
    )
    return dict(contrasts=contrasts, groups=groups, focus_summary=summary)


class Audit(AccuracyAudit):
    version = "G32"
    arms_per_group = len(ARMS)
    label_field = "g32_label"
    group_field = "triples_per_cell"
    check = staticmethod(_check)
    replay_info = staticmethod(_replay_info)
    diagnose = staticmethod(_diagnose)

    @staticmethod
    def heights(trace):
        return dict(d_o_proj=trace["o_rows"][0])


def verify(out):
    return g3_verify.verify(out, audit_type=Audit)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    result = verify(parser.parse_args().run_dir)
    print(json.dumps(result, indent=2, allow_nan=False))
    raise SystemExit(0 if result["status"] == "G32_PASS" else 1)
