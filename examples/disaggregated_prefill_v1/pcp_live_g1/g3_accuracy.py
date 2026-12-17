# SPDX-License-Identifier: Apache-2.0
"""Common per-stream evidence and cross-arm checks for the 16-stream decode controls."""

from __future__ import annotations

from itertools import combinations

import g3_verify
from g1_verify import LAYERS, require
from g32_plan import FOCUS
from review_g3 import _contrast, _mixed


def check_vectors(trace, n, fields, replay):
    require(len(trace["layers"]) == LAYERS, "Missing mixed layers")
    vectors = [trace["hidden"], *replay]
    for layer in trace["layers"]:
        require(set(layer) == set(fields), "Missing mixed layer evidence")
        vectors.extend(layer.values())
    for vector in vectors:
        require(isinstance(vector, list) and len(vector) == n, "Wrong number of traced decode slots")
        require(
            all(len(s) == 64 and bytes.fromhex(s).hex() == s for s in vector),
            "Invalid per-slot fingerprint",
        )


def focus_info(record, classes):
    mixed = record["mixed"][FOCUS]
    row = record["turns"]["bg"][FOCUS]
    key = (tuple(row["prompt_ids"]), tuple(row["output_ids"]))
    slot = mixed["slots"][0] if len(mixed["slots"]) == 1 else None
    return dict(
        trial=record["index"],
        group=record["pair"],
        arm=record["arm"],
        trajectory=classes.setdefault(key, len(classes) + 1),
        mixed_positions=mixed["mixed_positions"],
        before_send=mixed["before_send"],
        slot=slot,
    )


def compare_stream(left, right, stages, stream=FOCUS, *, check_repeat=True):
    """Never identify a stream by its index in the scheduler's request list."""
    a, b = (r["turns"]["bg"][stream] for r in (left, right))
    first = next((i for i, (x, y) in enumerate(zip(a["output_ids"], b["output_ids"])) if x != y), None)
    lhs, rhs = left["info"], right["info"]
    result = dict(trials=[lhs["trial"], rhs["trial"]], first_output=first)
    u, v = left["mixed"][stream], right["mixed"][stream]
    if len(u["slots"]) != 1 or len(v["slots"]) != 1:
        return dict(**result, excluded="ambiguous_slot")
    i, j = u["slots"][0], v["slots"][0]
    if u["mixed_positions"] != v["mixed_positions"]:
        return dict(**result, excluded="different_position")
    position = u["mixed_positions"][0]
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
        first_stage=first_layer(stages),
        same_hidden=x["hidden"][i] == y["hidden"][j],
    )
    excluded = None
    if result["first_history"] is not None:
        excluded = "different_kv"
    elif check_repeat and any(t["layer0"]["live_repeat"]["changed_rows"] for t in (lhs, rhs)):
        excluded = "unstable_repeat"
    return dict(**result, excluded=excluded)


def compare_groups(records, arms, compare):
    measured = {label: [r for r in records if r["pair"] and r["arm"] == label] for label in arms}
    contrasts = {f"{k}-{k}": _contrast(combinations(runs, 2)) for k, runs in measured.items()}
    for a, b in combinations(arms, 2):
        contrasts[f"{a}-{b}"] = _contrast(zip(measured[a], measured[b]))
    groups = []
    for group in zip(*(measured[k] for k in arms)):
        comparisons = {f"{a}-{b}": compare(x, y) for (a, x), (b, y) in combinations(zip(arms, group), 2)}
        groups.append(
            dict(
                group=group[0]["pair"],
                comparisons=comparisons,
                matched=all(c["excluded"] is None for c in comparisons.values()),
            )
        )
    return contrasts, groups


class AccuracyAudit(g3_verify.Audit):
    """Verify the same complete session evidence as G3 while excluding instrumented performance."""

    def __init__(self, out):
        super().__init__(out)
        self.classes = {}
        self.observations = []

    def _observe(self, turns, worker, summary):
        trace = self.check(worker, summary)
        item = dict(
            index=summary["index"],
            pair=summary["pair"],
            arm=summary[self.label_field],
            turns=turns,
            mixed=_mixed(turns, worker, include_slots=True),
            trace=trace,
        )
        item["info"] = focus_info(item, self.classes)
        item["info"]["layer0"] = self.replay_info(trace, item["info"]["slot"])
        self.observations.append(item)

    def _complete_cell(self):
        result = self.diagnose(self.observations)
        rows = {
            t[self.label_field]: dict(
                d_qkv=t["d_rows"], h_qkv=t["h_rows"], **self.heights(self.observations[t["index"]]["trace"])
            )
            for t in self.records[: self.arms_per_group]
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
        report[self.group_field] = report.pop("pairs_per_cell")
        return dict(**report, accuracy_only=True, focus_stream=FOCUS, trials=[t["info"] for t in self.observations])
