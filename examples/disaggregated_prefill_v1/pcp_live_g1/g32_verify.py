# SPDX-License-Identifier: Apache-2.0
"""Verify G3.2 receipts and separate matched decode histories from pre-existing divergence."""

from __future__ import annotations

import argparse
import json
from itertools import combinations
from pathlib import Path

import g3_verify
from g1_verify import LAYERS, require
from g32_plan import ARMS, FOCUS, REPLAYS, STAGES
from review_g3 import _contrast, _mixed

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
    vectors = [trace["hidden"], *trace["replay"].values()]
    for layer in trace["layers"]:
        require(set(layer) == set(FIELDS), "Missing mixed layer evidence")
        vectors.extend(layer.values())
    for vector in vectors:
        require(isinstance(vector, list) and len(vector) == n, "Wrong number of traced decode slots")
        require(
            all(len(s) == 64 and bytes.fromhex(s).hex() == s for s in vector),
            "Invalid per-slot fingerprint",
        )
    return trace


def _trial(record, classes):
    trace, mixed = record["trace"], record["mixed"][FOCUS]
    row = record["turns"]["bg"][FOCUS]
    key = (tuple(row["prompt_ids"]), tuple(row["output_ids"]))
    live = trace["layers"][0]["o_out"]
    replay = trace["replay"]
    slot = mixed["slots"][0] if len(mixed["slots"]) == 1 else None

    def compare(left, right):
        return dict(
            changed_rows=sum(a != b for a, b in zip(left, right)),
            focus_changed=left[slot] != right[slot] if slot is not None else None,
        )

    return dict(
        trial=record["index"],
        group=record["pair"],
        arm=record["g32_label"],
        trajectory=classes.setdefault(key, len(classes) + 1),
        mixed_positions=mixed["mixed_positions"],
        before_send=mixed["before_send"],
        slot=slot,
        layer0=dict(
            live_repeat=compare(live, replay["repeat"]),
            short_padded=compare(replay["short"], replay["padded"]),
            live_padded=compare(live, replay["padded"]),
            live_short=compare(live, replay["short"]),
        ),
    )


def _compare(left, right):
    """Never identify the focus stream by its index in the scheduler's request list."""
    a, b = (r["turns"]["bg"][FOCUS] for r in (left, right))
    first = next((i for i, (x, y) in enumerate(zip(a["output_ids"], b["output_ids"])) if x != y), None)
    lhs, rhs = left["info"], right["info"]
    result = dict(trials=[lhs["trial"], rhs["trial"]], first_output=first)
    i, j = lhs["slot"], rhs["slot"]
    if i is None or j is None:
        return dict(**result, excluded="ambiguous_slot")
    if lhs["mixed_positions"] != rhs["mixed_positions"]:
        return dict(**result, excluded="different_position")
    position = lhs["mixed_positions"][0]
    if a["prompt_ids"] != b["prompt_ids"] or first is not None and first < position:
        return dict(**result, excluded="different_tokens")
    if left["turns"]["append"]["prompt_ids"] != right["turns"]["append"]["prompt_ids"]:
        return dict(**result, excluded="different_append")
    x, y = left["trace"], right["trace"]
    layers = list(zip(x["layers"], y["layers"]))

    def first_layer(fields):
        return next(
            (dict(layer=k, field=f) for k, (u, v) in enumerate(layers) for f in fields if u[f][i] != v[f][j]), None
        )

    result.update(
        first_history=first_layer(("history",)),
        first_written=first_layer(("written",)),
        first_stage=first_layer(STAGES),
        same_hidden=x["hidden"][i] == y["hidden"][j],
    )
    if left["g32_label"] == "B1" and right["g32_label"] == "C":
        native, split = layers[0]
        result["layer0"] = dict(
            same_o_input=native["o_in"][i] == split["o_in"][j],
            same_o_output=native["o_out"][i] == split["o_out"][j],
            c_short_matches_c=y["replay"]["short"][j] == split["o_out"][j],
            c_padded_matches_b1=y["replay"]["padded"][j] == native["o_out"][i],
            b1_short_matches_c=x["replay"]["short"][i] == split["o_out"][j],
            b1_padded_matches_b1=x["replay"]["padded"][i] == native["o_out"][i],
        )
    excluded = None
    if result["first_history"] is not None:
        excluded = "different_kv"
    elif any(t["layer0"]["live_repeat"]["changed_rows"] for t in (lhs, rhs)):
        excluded = "unstable_repeat"
    return dict(**result, excluded=excluded)


def _diagnose(records):
    measured = {label: [r for r in records if r["pair"] and r["g32_label"] == label] for label in ARMS}
    contrasts = {f"{k}-{k}": _contrast(combinations(runs, 2)) for k, runs in measured.items()}
    for a, b in combinations(ARMS, 2):
        contrasts[f"{a}-{b}"] = _contrast(zip(measured[a], measured[b]))
    groups = []
    for group in zip(*(measured[k] for k in ARMS)):
        comparisons = {f"{a}-{b}": _compare(x, y) for (a, x), (b, y) in combinations(zip(ARMS, group), 2)}
        groups.append(
            dict(
                group=group[0]["pair"],
                comparisons=comparisons,
                matched=all(c["excluded"] is None for c in comparisons.values()),
            )
        )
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


class Audit(g3_verify.Audit):
    version = "G32"
    arms_per_group = 3

    def __init__(self, out):
        super().__init__(out)
        self.classes = {}
        self.observations = []

    def _observe(self, turns, worker, summary):
        trace = _check(worker, summary)
        item = dict(
            index=summary["index"],
            pair=summary["pair"],
            g32_label=summary["g32_label"],
            turns=turns,
            mixed=_mixed(turns, worker, include_slots=True),
            trace=trace,
        )
        item["info"] = _trial(item, self.classes)
        self.observations.append(item)

    def _complete_cell(self):
        result = _diagnose(self.observations)
        rows = {
            t["g32_label"]: dict(
                d_qkv=t["d_rows"], h_qkv=t["h_rows"], d_o_proj=self.observations[t["index"]]["trace"]["o_rows"][0]
            )
            for t in self.records[:3]
        }
        repeat_ok = all(not t["info"]["layer0"]["live_repeat"]["changed_rows"] for t in self.observations)
        ok = not self.changes and repeat_ok and result["focus_summary"]["matched"] == self.plan["pairs"]
        self.cells.append(
            dict(
                cell=0,
                suffix=4096,
                background=16,
                rows_per_layer=rows,
                status="OK" if ok else "REVIEW",
                mismatches_vs_warm_c=[dict(item, field=item["field"].removesuffix("_ids")) for item in self.changes],
                **result,
            )
        )
        self.records, self.changes = [], []

    def report(self):
        report = super().report()
        report["triples_per_cell"] = report.pop("pairs_per_cell")
        return dict(**report, accuracy_only=True, focus_stream=FOCUS, trials=[t["info"] for t in self.observations])


def verify(out):
    return g3_verify.verify(out, audit_type=Audit)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    result = verify(parser.parse_args().run_dir)
    print(json.dumps(result, indent=2, allow_nan=False))
    raise SystemExit(0 if result["status"] == "G32_PASS" else 1)
