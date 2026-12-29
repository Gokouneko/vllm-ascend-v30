# SPDX-License-Identifier: Apache-2.0
"""Pair 8192-token appends across decoder schedules, initiators and decode modes."""

from collections import Counter, defaultdict
from itertools import product
from math import isclose, isfinite

import g538_stats
from g1_verify import require
from g513_verify import MATCHED
from g534_stats import ADJUSTED, PRE, REPEATS, TPOT
from g535_model import MOE
from g536_config import memory_plan
from g536_verify import validate_receipt
from g537_stats import SLOTS, _metric, _record_score
from g539_plan import order_for

PEAK = "bg_append_max_gap_ms"
TTFT = "append_ttft_ms"
BASE = (TPOT, TTFT, "warm_ms", "prefix_budget_ms", "mixed_ms", "exchange_ms")
SIGNED = (ADJUSTED, "mixed_gap_excess_ms", "mixed_tpot_excess_ms")
METRICS = (*BASE, PEAK, PRE, *SIGNED)


def _check_arm(arm, slot, load, chunks):
    native, audit = slot.startswith("native"), slot == "audit"
    width = 1 if native else 4
    checked = 2 * MOE.layers if audit else 0
    size = 8192 // chunks
    steps = arm["steps"]
    require(
        arm["width"] == width
        and arm["prefix_phase"] == ("native" if native else "prime")
        and arm["prefix_audit"] is audit
        and arm["checked_tensors"] == checked * chunks
        and arm["reuse_hit"] == 16384
        and len(steps) == chunks
        and all(
            s["tokens"] == size
            and s["index"] == i
            and s["shard"] == size // width
            and s["prefix"] == 8192 + i * size
            and s["checked_tensors"] == checked
            for i, s in enumerate(steps)
        ),
        "Wrong G5.39 schedule, prefix or independent audit coverage",
    )
    if audit:
        return
    outputs, t = arm["outputs_sha256"], arm["timing"]
    hashes = [arm["inputs_sha256"], arm["reuse_prompt_sha256"], outputs["append"], outputs["reuse"], *outputs["bg"]]
    require(
        isinstance(outputs["bg"], list)
        and len(outputs["bg"]) == load
        and all(isinstance(h, str) and h for h in hashes),
        "Incomplete G5.39 input or output hashes",
    )
    for key in METRICS:
        v = t[key]
        require(
            (v is None and key not in BASE) or (type(v) in (float, int) and isfinite(v) and (key in SIGNED or v >= 0)),
            f"Invalid G5.39 metric {key}",
        )
    require(
        t[TPOT] > 0
        and all(isclose(t[key], sum(s[key] for s in steps)) for key in ("mixed_ms", "exchange_ms"))
        and isclose(t["warm_ms"] + t[TTFT], t["prefix_budget_ms"]),
        "Wrong G5.39 step cost or preparation budget",
    )
    pre = t[PRE]
    gaps = [s["mean_gap_ms"] for s in steps]
    excess = sum(gaps) - chunks * pre if pre is not None and None not in gaps else None
    expected = {
        ADJUSTED: t[TPOT] - pre if pre is not None else None,
        "mixed_gap_excess_ms": excess,
        "mixed_tpot_excess_ms": excess / 127 if excess is not None else None,
    }
    for key, value in expected.items():
        require(
            t[key] is None if value is None else t[key] is not None and isclose(t[key], value, abs_tol=1e-8),
            f"Inconsistent G5.39 {key}",
        )


def _grid(cases, smoke, four_streams):
    deployments = defaultdict(list)
    for c in cases:
        require(
            c["mode"] in ("graph", "eager")
            and type(c["chunks"]) is int
            and c["chunks"] in (1, 2, 4)
            and c["suffix"] == 8192,
            "Invalid G5.39 schedule",
        )
        deployments[c["mode"], c["chunks"]].append(c)
    modes = sorted({mode for mode, _ in deployments})
    counts = sorted({k for _, k in deployments})
    require(
        "graph" in modes and 1 in counts and len(counts) >= 2 and set(deployments) == set(product(modes, counts)),
        "G5.39 needs a single step and matched chunk schedules in every mode",
    )
    reference = None
    grid = defaultdict(dict)
    for (mode, k), rows in deployments.items():
        loads, _, owners = g538_stats._validate(rows, smoke, four_streams=four_streams)
        order = {}
        for c in rows:
            key = c["background"], c["seed"], c["owner"]
            order[key] = c["order"]
            for slot, arm in c["arms"].items():
                _check_arm(arm, slot, c["background"], k)
            grid[key][mode, k] = c
        require(reference is None or reference == order, "Mismatched owners, seeds or timing orders in G5.39")
        reference = order
    return loads, owners, modes, counts, grid


def _matched(rows):
    digests, excluded = defaultdict(set), set()
    for (seed, _), group in rows.items():
        for c in group.values():
            digests[seed].update(c["arms"][slot]["inputs_sha256"] for slot in SLOTS)
            for a, b in MATCHED:
                pair = c["comparisons"][f"{a}_vs_{b}"]
                if not (pair["same_inputs"]["append"] and pair["eligible"]["append"]):
                    excluded.add(seed)
    excluded.update(seed for seed, hashes in digests.items() if len(hashes) != 1)
    return sorted(digests.keys() - excluded), sorted(excluded)


def _contrast(rows, matched, baseline, target, arm):
    """Keep the same timing seeds across all schedules. Score each matched output independently."""
    pairs = defaultdict(list)
    scores = {
        turn: Counter(n=0, excluded=0, both_correct=0, both_wrong=0, lost=0, gained=0, changed=0)
        for turn in ("append", "reuse")
    }
    bg = Counter(n=0, excluded=0, changed=0)
    for (seed, _), group in rows.items():
        for i in REPEATS:
            a, b = group[baseline]["arms"][f"{arm}{i}"], group[target]["arms"][f"pcp{i}"]
            if seed in matched:
                pairs[seed].append((a, b))
            x, y = a["outputs_sha256"], b["outputs_sha256"]
            same = a["inputs_sha256"] == b["inputs_sha256"]
            eligible = dict(append=same, reuse=same and a["reuse_prompt_sha256"] == b["reuse_prompt_sha256"])
            if baseline == target:
                pair = group[target]["comparisons"][f"native{i}_vs_pcp{i}"]
                for turn in scores:
                    eligible[turn] &= pair["same_inputs"][turn] and pair["eligible"][turn]
            eligible["reuse"] &= not (a["reuse_leaked"] or b["reuse_leaked"])
            for turn, counts in scores.items():
                if eligible[turn]:
                    _record_score(counts, a["correct"][turn], b["correct"][turn])
                    counts["changed"] += x[turn] != y[turn]
                else:
                    counts["excluded"] += 1
            bg["n" if eligible["append"] else "excluded"] += len(x["bg"])
            if eligible["append"]:
                bg["changed"] += sum(u != v for u, v in zip(x["bg"], y["bg"]))

    timing = {key: _metric(pairs, key) for key in METRICS}
    for key, metric in timing.items():
        # The left side may also be four-card PCP. Signed excess times have no meaningful percentage.
        ms = metric["mean_ms"]
        ms["baseline"] = ms.pop("native")
        if key in SIGNED:
            metric["change_pct"] = None
    return dict(timing=timing, paired_scores={k: dict(v) for k, v in dict(scores, background=bg).items()})


def _block(rows, matched, modes, counts):
    result = {mode: {} for mode in modes}
    for mode, k in product(modes, counts):
        key = mode, k
        cell = result[mode][str(k)] = dict(vs_native=_contrast(rows, matched, key, key, "native"))
        if k > 1:
            for arm in ("pcp", "native"):
                cell[f"vs_single_{arm}"] = _contrast(rows, matched, (mode, 1), key, arm)
    if "eager" in modes:
        for k in counts:
            cell = result["graph"][str(k)]
            cell["vs_eager_pcp"] = _contrast(rows, matched, ("eager", k), ("graph", k), "pcp")
            if k > 1:
                eager = result["eager"][str(k)]
                a, b = (c["vs_single_pcp"]["timing"][TPOT]["delta_ms"]["mean"] for c in (eager, cell))
                cell["chunk_change_vs_eager_ms"] = b - a if matched else None
    return result


def _issues(cell):
    for name, comparison in cell.items():
        if not name.startswith("vs_"):
            continue
        if any(m["missing_seeds"] for m in comparison["timing"].values()):
            yield "incomplete_windows"
        for turn, scores in comparison["paired_scores"].items():
            for field in ("changed", "lost", "both_wrong", "excluded"):
                if scores.get(field):
                    yield f"{turn}_{field}"


def summarize(cases, label="G539", *, four_streams=False):
    require(label in ("G539", "G539_SMOKE"), "Expected G5.39")
    smoke = label == "G539_SMOKE"
    require(type(four_streams) is bool and not (four_streams and smoke), "Invalid G5.39 four-stream profile")
    loads, owners, modes, counts, grid = _grid(cases, smoke, four_streams)
    reasons = {"smoke_only" if smoke else "diagnostic_only"}
    if four_streams:
        reasons.add("four_streams_only")
    result = {}
    for load in loads:
        rows = {(s, d): grid[n, s, d] for n, s, d in sorted(grid) if n == load}
        matched, excluded = _matched(rows)
        if excluded:
            reasons.add(f"bg{load}_different_inputs")
        by_mode = _block(rows, matched, modes, counts)
        block = dict(matched_seeds=matched, excluded_seeds=excluded, by_mode=by_mode)
        if not smoke:
            block["by_owner"] = {
                str(d): _block({key: v for key, v in rows.items() if key[1] == d}, matched, modes, counts)
                for d in owners
            }
        if any(
            not p["same_outputs"] for group in rows.values() for c in group.values() for p in c["comparisons"].values()
        ):
            reasons.add(f"bg{load}_trajectory_changed")
        for cells in by_mode.values():
            for cell in cells.values():
                reasons.update(f"bg{load}_{issue}" for issue in _issues(cell))
        result[str(load)] = block
    return dict(status=f"{label}_REVIEW", by_background=result, cases=cases, review_reasons=sorted(reasons))


def _delta(metric):
    value = metric["delta_ms"]["mean"]
    if value is None:
        return "n/a"
    return f"{value:+.3f}" + ("*" if metric["missing_seeds"] else "")


def table(report):
    lines = ["TPOT (ms/token)  streams steps   native     PCP4  vs native  vs 1-step PCP4    faster pairs/seeds"]
    details = ["PCP4 vs 1-step   streams steps   peak ms    TTFT ms  mixed ms   exch ms  adjusted TPOT ms/token"]
    for load, block in report["by_background"].items():
        for mode, cells in block["by_mode"].items():
            for k, cell in cells.items():
                prefix = f"{mode:>6} {int(load):16} {int(k):5}"
                value = cell["vs_native"]["timing"][TPOT]
                if not value["n"]:
                    lines.append(f"{prefix}   no matched inputs")
                    continue
                mean = value["mean_ms"]
                row = f"{prefix} {mean['baseline']:8.3f} {mean['pcp']:8.3f} {value['delta_ms']['mean']:+10.3f}"
                if "vs_single_pcp" in cell:
                    single = cell["vs_single_pcp"]["timing"][TPOT]
                    delta = single["delta_ms"]
                    row += (
                        f" {delta['mean']:+8.3f}   {single['change_pct']:+7.2f}%"
                        f"   {delta['faster_pairs']}/{single['pairs']}    {delta['faster_seeds']}/{single['n']}"
                    )
                    timing = cell["vs_single_pcp"]["timing"]
                    keys = PEAK, TTFT, "mixed_ms", "exchange_ms", ADJUSTED
                    details.append(prefix + "".join(f"{_delta(timing[key]):>10}" for key in keys))
                lines.append(row)
    if len(details) > 1:
        lines.extend(details)
        if any("*" in row for row in details):
            lines.append("* Partial seed coverage. See missing_seeds in summary.json.")
    return "\n".join(lines)


def _replays(report):
    """Check all archived replay counts and link each measured arm to its exact mixed steps."""
    execution = report["execution"]
    four_streams = report.get("g539_four_streams", False)
    warmup, expected = (3, 9) if report["smoke"] else (3, 34) if four_streams else (12, 133)
    fixed_load = None
    if four_streams:
        devices, memory = report["devices"], report["memory"]
        require(len(set(devices)) == len(devices) == 4, "Wrong G5.39 PCP group")
        profile = dict(g538_sweep=True, owner=devices[-1], background=4, suffix=8192)
        fixed_load = devices[-1], 4
        require(
            memory == memory_plan([profile], memory["hccl_mb"])
            and all(c["owner"] == devices[-1] for c in report["cases"]),
            "Wrong G5.39 four-stream owner or memory profile",
        )
    require(
        set(execution) == set(report["deployment_order"]) and report["trials"] == expected * len(execution),
        "Incomplete G5.39 execution summary",
    )
    for name, rows in execution.items():
        mode, chunks = name.split("-")
        spec = dict(
            g539_chunked=True,
            g539_four_streams=four_streams,
            g535_smoke=report["smoke"],
            g536_mode=mode,
            chunks=int(chunks),
        )
        require(len(rows) == expected, "Incomplete G5.39 receipts")
        observed = {}
        for c in report["cases"]:
            if c["mode"] == mode and c["chunks"] == int(chunks):
                for arm in c["arms"].values():
                    observed[arm["index"]] = (c["owner"], c["background"])
        require(set(observed) == set(range(warmup, expected - 1)), "Missing G5.39 arms")
        for index, row in enumerate(rows):
            owner, load = observed.get(index, fixed_load or (row["owner"], row["background"]))
            trial = dict(index=index, owner=owner, background=load, chunks=int(chunks), suffix=8192)
            validate_receipt(row, spec, trial, name)


def review(report):
    label = "G539_SMOKE" if report["smoke"] else "G539"
    require(type(report["smoke"]) is bool and report["status"] == f"{label}_REVIEW", "Expected completed G5.39 summary")
    result = summarize(report["cases"], label, four_streams=report.get("g539_four_streams", False))
    deployments = {f"{c['mode']}-{c['chunks']}" for c in report["cases"]}
    require(
        result["by_background"] == report["by_background"]
        and report["deployment_order"] == order_for(report["schedules"], report["with_eager"])
        and set(report["deployment_order"]) == deployments,
        "G5.39 summary differs from paired observations or deployment list",
    )
    _replays(report)
    return table(result)


if __name__ == "__main__":
    import argparse
    import json
    from pathlib import Path

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("summary", type=Path, help="Decompressed G5.39 summary.json")
    print(review(json.loads(parser.parse_args().summary.read_bytes())))
