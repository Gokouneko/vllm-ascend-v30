# SPDX-License-Identifier: Apache-2.0
"""Verify all G3.4 requests, join post-mixed decode rows and time only matching uninstrumented pairs."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from statistics import median

import g3_verify
from g1_verify import LAYERS, require
from g2_audit import compare_rows
from g2_verify import _identity
from g3_accuracy import check_vectors, compare_stream
from g32_plan import FOCUS
from g34_plan import ARMS, PHASES, STAGES, heights
from review_g3 import _mixed

METRICS = (
    "bg_tpot_mean_ms",
    "bg_append_max_gap_ms",
    "append_ttft_ms",
    "d_mixed_ms",
    "bg_tpot_without_peak_ms",
    "bg_peak_excess_ms",
    "bg_first32_gap_ms",
    "bg_pre_send_gap_ms",
    "d_exchange_ms",
)


def _map_rows(turns, worker, order):
    mixed = _mixed(turns, worker, include_slots=True)
    if order == []:
        return mixed
    require(len(order) == len(mixed) and set(order) == set(worker["peers"]), "Unexpected mixed runner request order")
    for row, item in zip(turns["bg"], mixed):
        hits = [j for j, rid in enumerate(order) if _identity(rid, row)]
        require(len(hits) == 1 and hits[0] in item["slots"], "Runner order contradicts observed decode tokens")
        pos = worker["decode_lengths"][hits[0]] - row["prompt_tokens"]
        item.update(slots=hits, mixed_positions=[pos], ambiguous=False)
    require(len({item["slots"][0] for item in mixed}) == len(mixed), "Repeated runner slot")
    return mixed


def _check_tail(tail, row, mixed):
    widths, slots = tail["widths"], tail["slots"]
    ids, prompt = row["output_ids"], row["prompt_tokens"]
    start = len(ids) - len(widths)
    require(
        _identity(tail["request"], row)
        and start - 1 in mixed["mixed_positions"]
        and len(widths) == len(slots) == len(tail["rows"])
        and all(type(n) is int and 1 <= n <= 17 for n in widths)
        and all(type(rows) is int and rows >= n for rows, n in zip(tail["rows"], widths))
        and all(j is None or type(j) is int and 0 <= j < n for j, n in zip(slots, widths)),
        "Follow-up decode length, identity or slot mismatch",
    )
    if not widths or None in slots:
        require(not any(k in tail for k in ("hidden", "positions", "ids")), "Unaligned follow-up evidence")
        return
    require(
        tail["positions"] == list(range(prompt + start - 1, prompt + len(ids) - 1))
        and tail["ids"] == ids[start - 1 : -1]
        and len(tail["hidden"]) == len(widths)
        and all(len(s) == 64 and bytes.fromhex(s).hex() == s for s in tail["hidden"]),
        "Follow-up input or hidden trace does not match the stream",
    )


def _observe(turns, worker, summary, *, version="g34", stages=STAGES, extra_keys=(), mlp_rows=None):
    label, phase = summary[f"{version}_label"], summary["phase"]
    data = worker[version]
    expected = [mlp_rows] if mlp_rows is not None else heights(label, summary["background"], summary["suffix"] // 2)
    require(
        worker[f"{version}_label"] == label
        and worker["phase"] == phase
        and data["mlp_rows"] == [expected] * LAYERS
        and all(type(v) is int for shape in data["mlp_rows"] for v in shape),
        "Wrong phase, arm or MLP partition",
    )
    mixed = _map_rows(turns, worker, data["order"])
    keys = {"mlp_rows", "order", *extra_keys}
    if phase == "trace":
        keys.update(("layers", "hidden"))
        check_vectors(data, summary["background"], (*stages, "history", "written"), [])
        if summary["background"] > FOCUS:
            keys.add("tail")
            _check_tail(data["tail"], turns["bg"][FOCUS], mixed[FOCUS])
    require(set(data) == keys, "Missing trace evidence or instrumented timing run")
    return dict(info=dict(trial=summary["index"]), turns=turns, trace=data, mixed=mixed, summary=summary)


def _later(left, right, first_output):
    # Stop at the first changed token. Subsequent requests would feed different input tokens.
    a, b = left["trace"]["tail"], right["trace"]["tail"]
    start = left["mixed"][FOCUS]["mixed_positions"][0] + 1
    limit = len(a["widths"]) if first_output is None else max(0, first_output - start + 1)
    require(len(a["widths"]) == len(b["widths"]), "Mismatched lengths after aligned mixed step")
    result = {}
    for key in ("widths", "slots", "rows", "hidden"):
        if key not in a or key not in b or key == "slots" and (None in a[key] or None in b[key]):
            result[key] = "unavailable"
            continue
        index = next((i for i in range(limit) if a[key][i] != b[key][i]), None)
        result[key] = None if index is None else start + index
    for pos in (result["hidden"], first_output):
        if type(pos) is int and pos >= start:
            result[f"at_{pos}"] = [[r[k][pos - start] for k in ("widths", "slots", "rows")] for r in (a, b)]
    return result


def _trace_pairs(pairs, stages=STAGES):
    focus, aligned, excluded = [], [], Counter()
    for left, right in pairs:
        for stream in range(len(left["mixed"])):
            p = compare_stream(left, right, stages, stream, check_repeat=False)
            if p["excluded"]:
                excluded[p["excluded"]] += 1
            else:
                aligned.append(p)
            if stream == FOCUS:
                p.update(
                    group=left["summary"]["pair"],
                    mixed_positions=[r["mixed"][stream]["mixed_positions"] for r in (left, right)],
                    mixed_slots=[r["mixed"][stream]["slots"] for r in (left, right)],
                )
                if p["excluded"] is None:
                    p["later"] = _later(left, right, p["first_output"])
                focus.append(p)
    states = [p for p in aligned if p["first_written"] is None and p["same_hidden"]]
    return dict(
        aligned=len(aligned),
        excluded=excluded,
        same_hidden_kv=len(states),
        same_output=sum(p["first_output"] is None for p in aligned),
        same_output_hidden_kv=sum(p["first_output"] is None for p in states),
        same_all_stages=sum(p["first_stage"] is None for p in states),
        first_stage=Counter(
            f"{p['first_stage']['layer']}.{p['first_stage']['field']}" for p in aligned if p["first_stage"]
        ),
        focus=focus,
    )


def _eligibility(left, right):
    changes = compare_rows(left["turns"], right["turns"])["mismatches"]
    if changes:
        if any(d["turn"] != "bg" for d in changes):
            return "target_changed"
        if all(
            d["field"] == "output_ids"
            and all(d["position"] < r["mixed"][d["index"]]["before_send"] for r in (left, right))
            for d in changes
        ):
            return "changed_before_append"
        return "background_changed"
    for a, b in zip(left["mixed"], right["mixed"]):
        if a["ambiguous"] or b["ambiguous"]:
            return "ambiguous_position"
        if a["mixed_positions"] != b["mixed_positions"]:
            return "different_position"
    return None


def _timing_pairs(pairs):
    valid, dropped = [], []
    for left, right in pairs:
        a, b = left["summary"], right["summary"]
        reason = _eligibility(left, right)
        if reason:
            dropped.append(dict(group=a["pair"], reason=reason))
        else:
            valid.append((a, b))
    metrics = {}
    for key in METRICS:
        values = [(a["metrics"][key], b["metrics"][key]) for a, b in valid]
        if not values or any(None in v for v in values):
            metrics[key] = None
            continue
        deltas = [y - x for x, y in values]
        by_order = {}
        for earlier, name in ((True, "b1_first"), (False, "pcp_first")):
            subset = [delta for (a, b), delta in zip(valid, deltas) if (a["index"] < b["index"]) == earlier]
            by_order[name] = median(subset) if subset else None
        metrics[key] = dict(
            b1_ms=median(x for x, _ in values),
            pcp_ms=median(y for _, y in values),
            delta_ms=median(deltas),
            wins=sum(d < 0 for d in deltas),
            by_order=by_order,
        )
    return dict(
        valid_groups=[a["pair"] for a, _ in valid],
        dropped=dropped,
        metrics=metrics,
        deltas=[
            dict(
                group=a["pair"],
                b1_first=a["index"] < b["index"],
                ms=[
                    None if a["metrics"][f] is None or b["metrics"][f] is None else b["metrics"][f] - a["metrics"][f]
                    for f in METRICS[:4]
                ],
            )
            for a, b in valid
        ],
    )


class Audit(g3_verify.Audit):
    version = "G34"
    arms_per_group = len(ARMS)

    def __init__(self, out):
        super().__init__(out)
        self.observed = []
        self.per_cell = (PHASES[0][1] + 1) * len(ARMS)

    def _observe(self, turns, worker, summary):
        self.observed.append(_observe(turns, worker, summary))

    def _complete_cell(self):
        cell = len(self.cells)
        phase, count = PHASES[cell]
        by_arm = {
            k: [r for r in self.observed if r["summary"]["pair"] and r["summary"]["g34_label"] == k] for k in ARMS
        }
        compare = _trace_pairs if phase == "trace" else _timing_pairs
        results = {k: compare(zip(by_arm["B1"], by_arm[k])) for k in ARMS[1:]}
        complete = not self.changes
        if phase == "trace":
            complete = complete and all(
                result["aligned"] == count * 16 == result["same_output_hidden_kv"] == result["same_all_stages"]
                and all(p.get("later", {}).get("hidden") is None for p in result["focus"])
                for result in results.values()
            )
        else:
            complete = complete and all(
                len(result["valid_groups"]) == count and all(result["metrics"][k] is not None for k in METRICS[:4])
                for result in results.values()
            )
        self.cells.append(
            dict(
                cell=cell,
                phase=phase,
                groups=count,
                status="OK" if complete else "REVIEW",
                first_trial=self.records[0]["index"],
                last_trial=self.records[-1]["index"],
                runner_order_trials=sum(bool(r["trace"]["order"]) for r in self.observed),
                differences_vs_warmup=Counter(item["turn"] for item in self.changes),
                comparisons=results,
            )
        )
        self.per_cell = (PHASES[-1][1] + 1) * len(ARMS)
        self.records, self.observed, self.changes = [], [], []

    def report(self):
        report = super().report()
        report.pop("pairs_per_cell")
        return dict(
            **report,
            focus_stream=FOCUS,
            delta_fields=METRICS[:4],
            mlp_rows={label: heights(label, 16, 2048) for label in ARMS},
        )


def verify(out):
    return g3_verify.verify(out, audit_type=Audit)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    result = verify(parser.parse_args().run_dir)
    print(json.dumps(result, allow_nan=False, indent=2))
    raise SystemExit(0 if result["status"] == "G34_PASS" else 1)
