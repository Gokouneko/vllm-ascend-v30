# SPDX-License-Identifier: Apache-2.0
"""Compare four-card PCP with local appends on the same input seeds across lengths."""

from collections import Counter, defaultdict
from itertools import product
from math import isclose, isfinite

import g533_windows
from g1_verify import require
from g5_sweeps import CONTROL_SEED, MOE_LENGTHS
from g513_verify import MATCHED, PAIRS
from g520_plan import LOADS
from g534_stats import PRE, REPEATS, TPOT
from g536_config import decode_loads, memory_plan
from g536_verify import validate_receipt
from g537_stats import SLOTS, _metric, _record_score

BASE = (TPOT, "append_ttft_ms", "warm_ms", "warm_plus_ttft_ms", "mixed_ms", "exchange_ms")
WINDOWS = ("bg_peak_mean_ms", "bg_peak_contribution_ms", "bg_other_contribution_ms", PRE, "bg_post_mean_ms")


def _validate(cases, smoke, *, four_streams=False, single_owner=False, owner_loads=None, seed_base=CONTROL_SEED):
    lengths = sorted({c["suffix"] for c in cases})
    owners = sorted({c["owner"] for c in cases})
    loads = decode_loads(smoke or four_streams, owner_loads)
    seeds = range(seed_base + 1, seed_base + (2 if smoke else 7))
    require(
        lengths
        and set(lengths) <= set(MOE_LENGTHS)
        and len(owners) == (1 if smoke or four_streams or single_owner else 2)
        and all(type(d) is int and d >= 0 for d in owners),
        "Invalid G5.38 lengths or owners",
    )
    cells = defaultdict(list)
    for c in cases:
        require(
            all(type(c[k]) is int for k in ("suffix", "iteration", "seed", "background"))
            and c["seed"] == seed_base + c["iteration"]
            and c["order"] in ("ABBA", "BAAB")
            and set(c["arms"]) == {*SLOTS, "audit"}
            and set(c["comparisons"]) == {f"{a}_vs_{b}" for a, b in PAIRS},
            "Incomplete G5.38 timing case",
        )
        for arm in c["arms"].values():
            require(
                type(arm["reuse_leaked"]) is bool
                and all(type(arm["correct"][turn]) is bool for turn in ("append", "reuse")),
                "Invalid G5.38 retrieval score",
            )
        cells[c["background"], c["suffix"], c["owner"]].append(c)
    require(set(cells) == set(product(loads, lengths, owners)), "Incomplete G5.38 grid")
    for rows in cells.values():
        require(
            Counter(c["seed"] for c in rows) == Counter(seeds)
            and (smoke or Counter(c["order"] for c in rows) == {"ABBA": 3, "BAAB": 3}),
            "Unbalanced G5.38 seeds or timing orders",
        )
    return loads, lengths, owners


def _complete(arm):
    """Endpoint TPOT remains measurable when coalesced token arrivals preclude the gap breakdown."""
    timing = arm["timing"]
    for k in (*BASE, *WINDOWS):
        v = timing[k]
        require(
            (k in WINDOWS and v is None) or (type(v) in (int, float) and isfinite(v) and v >= 0),
            f"Invalid G5.38 metric {k}",
        )
    require(
        timing[TPOT] > 0 and isclose(timing["warm_ms"] + timing["append_ttft_ms"], timing["warm_plus_ttft_ms"]),
        "Invalid G5.38 TPOT or preparation time",
    )
    if "excluded" in arm["windows"] or any(timing[k] is None for k in WINDOWS):
        return False
    g533_windows._verify(arm["windows"], timing)
    require(
        isclose(timing["bg_peak_mean_ms"], arm["windows"]["peak"])
        and isclose(timing["bg_peak_contribution_ms"] + timing["bg_other_contribution_ms"], timing[TPOT]),
        "Inconsistent G5.38 peak or TPOT decomposition",
    )
    return True


def _matched(rows):
    """One mismatch removes the seed from the timing comparison at every length of this load."""
    excluded, missing, digests = defaultdict(set), set(), defaultdict(set)
    histories = defaultdict(set)
    for c in rows:
        seed, length = c["seed"], c["suffix"]
        histories[seed].add(c["history_and_background_sha256"])
        pairs = [c["comparisons"][f"{a}_vs_{b}"] for a, b in MATCHED]
        if not all(p["same_inputs"]["append"] and p["eligible"]["append"] for p in pairs):
            excluded[seed].add(length)
        for slot in SLOTS:
            arm = c["arms"][slot]
            if not _complete(arm):
                missing.add(seed)
            digests[seed, length].add(arm["append_prompt_sha256"])
    for (seed, length), values in digests.items():
        if len(values) != 1 or not all(values) or len(histories[seed]) != 1 or not all(histories[seed]):
            excluded[seed].add(length)
    seeds = {c["seed"] for c in rows} - excluded.keys()
    return seeds, {str(k): sorted(v) for k, v in sorted(excluded.items())}, missing & seeds


def _scores(rows):
    # A timing exclusion elsewhere in the sweep does not invalidate a directly comparable answer.
    scores = {
        turn: Counter(n=0, excluded=0, both_correct=0, both_wrong=0, lost=0, gained=0, changed=0)
        for turn in ("append", "reuse")
    }
    background = Counter(n=0, excluded=0, changed=0)
    for c in rows:
        for i in REPEATS:
            left, right = (c["arms"][f"{arm}{i}"] for arm in ("native", "pcp"))
            pair = c["comparisons"][f"native{i}_vs_pcp{i}"]
            changes = Counter(v["turn"] for v in pair["first_changes"])
            matched = (
                bool(left["append_prompt_sha256"]) and left["append_prompt_sha256"] == right["append_prompt_sha256"]
            )
            for turn, counts in scores.items():
                same = matched and pair["same_inputs"][turn] and pair["eligible"][turn]
                if turn == "append":
                    background["n" if same else "excluded"] += c["background"]
                    if same:
                        background["changed"] += changes["bg"]
                if not same or (turn == "reuse" and (left["reuse_leaked"] or right["reuse_leaked"])):
                    counts["excluded"] += 1
                    continue
                _record_score(counts, left["correct"][turn], right["correct"][turn])
                counts["changed"] += int(changes[turn] > 0)
    return {k: dict(v) for k, v in dict(scores, background=background).items()}


def _block(rows, matched, missing):
    groups = defaultdict(list)
    for c in rows:
        if c["seed"] in matched:
            groups[c["seed"]].extend((c["arms"][f"native{i}"], c["arms"][f"pcp{i}"]) for i in REPEATS)
    timing = {k: _metric(groups, k) for k in BASE}
    # Require every length to have complete gaps on a seed before comparing contributions.
    complete = {seed: pairs for seed, pairs in groups.items() if seed not in missing}
    for k in WINDOWS:
        timing[k] = dict(_metric(complete, k), missing_seeds=sorted(missing))
    if missing:
        timing["partition_tpot_ms"] = dict(_metric(complete, TPOT), missing_seeds=sorted(missing))
    return dict(timing=timing, paired_scores=_scores(rows))


def _best(cells):
    """Report tied improvements. A sweep with no gains has no winning length."""
    metrics = {int(length): cell["timing"][TPOT] for length, cell in cells.items()}

    def winners(values):
        improved = {length: x for length, x in values.items() if x is not None and x < 0}
        if not improved:
            return []
        best = min(improved.values())
        return sorted(length for length, x in improved.items() if isclose(x, best))

    return dict(
        absolute_tokens=winners({n: t["delta_ms"]["mean"] for n, t in metrics.items()}),
        relative_tokens=winners({n: t["change_pct"] for n, t in metrics.items()}),
    )


def summarize(cases, label="G538", *, four_streams=False, single_owner=False):
    require(label in ("G538", "G538_SMOKE"), "Expected G5.38")
    smoke = label == "G538_SMOKE"
    require(
        type(four_streams) is bool and type(single_owner) is bool and sum((smoke, four_streams, single_owner)) <= 1,
        "Conflicting G5.38 workload profiles",
    )
    loads, lengths, owners = _validate(cases, smoke, four_streams=four_streams, single_owner=single_owner)
    result, reasons = {}, {"smoke_only" if smoke else "diagnostic_only"}
    if four_streams or single_owner:
        reasons.add("four_streams_only" if four_streams else "single_owner")
    for load in loads:
        rows = [c for c in cases if c["background"] == load]
        matched, excluded, missing = _matched(rows)
        if excluded:
            reasons.add(f"bg{load}_different_inputs")
        if missing:
            reasons.add(f"bg{load}_incomplete_windows")
        cells = {}
        for length in lengths:
            selected = [c for c in rows if c["suffix"] == length]
            cell = _block(selected, matched, missing)
            cell["by_owner"] = {
                str(d): _block([c for c in selected if c["owner"] == d], matched, missing) for d in owners
            }
            for turn in ("append", "reuse"):
                for key in ("lost", "both_wrong", "excluded"):
                    if cell["paired_scores"][turn][key]:
                        reasons.add(f"bg{load}_u{length}_{turn}_{key}")
            if any(not p["same_outputs"] for c in selected for p in c["comparisons"].values()):
                reasons.add(f"bg{load}_u{length}_trajectory_changed")
            cells[str(length)] = cell
        result[str(load)] = dict(
            matched_seeds=sorted(matched),
            excluded_seeds=excluded,
            missing_window_seeds=sorted(missing),
            by_length=cells,
            best_observed=_best(cells),
        )
    return dict(status=f"{label}_REVIEW", review_reasons=sorted(reasons), by_background=result, cases=cases)


def table(report):
    """Print endpoint TPOT even if a timing window could not be reconstructed."""
    lines = ["TPOT (ms/token)   tokens   native     PCP4    delta    change   faster pairs   faster seeds"]
    for load, block in report["by_background"].items():
        for length, cell in sorted(block["by_length"].items(), key=lambda pair: int(pair[0])):
            item = cell["timing"][TPOT]
            prefix = f"{load:>2} streams       {length:>7}"
            if not item["n"]:
                lines.append(f"{prefix}   no matched inputs")
                continue
            ms, delta = item["mean_ms"], item["delta_ms"]
            lines.append(
                f"{prefix} {ms['native']:8.3f} {ms['pcp']:8.3f} {delta['mean']:+8.3f} {item['change_pct']:+8.2f}%"
                f"      {delta['faster_pairs']:2}/{item['pairs']:<2}           {delta['faster_seeds']}/{item['n']}"
            )
        if report["status"] == "G538_REVIEW":
            best = block["best_observed"]
            lines.append(
                f"Best observed reduction for {load} streams (new tokens)   "
                f"ms/token={best['absolute_tokens']}   percent={best['relative_tokens']}"
            )
    return "\n".join(lines)


def _single_owner_evidence(report, four_streams):
    """Check that the sole initiator, KV allocation and graph receipts match the reduced matrix."""
    devices, memory = report["devices"], report["memory"]
    lengths, loads = report["lengths"], LOADS[:1] if four_streams else LOADS
    require(len(set(devices)) == len(devices) == 4, "Wrong G5.38 PCP group")
    owner = devices[-1]
    profile = dict(g538_sweep=True, owner=owner, background=max(loads), suffix=max(lengths))
    require(
        memory == memory_plan([profile], memory["hccl_mb"]) and all(c["owner"] == owner for c in report["cases"]),
        "Wrong G5.38 initiator or memory profile",
    )
    # Per length and load: 3 warmups, then six sets of 4 timed runs and one independent audit.
    cells = len(loads) * len(lengths)
    total = 33 * cells + 1
    require(
        report["trials"] == len(report["execution"]) == total
        and report["warmup_trials"] == 3 * cells
        and report["timing_trials"] == 24 * cells
        and report["audit_trials"] == 6 * cells
        and report["pcp_trials"] == 20 * cells + 1
        and report["drain_trials"] == report["groups_closed"] == 1,
        "Incomplete G5.38 single-owner run",
    )
    warmup = [(n, k) for k in reversed(lengths) for n in reversed(loads) for _ in range(3)]
    observed = {a["index"]: (c["background"], c["suffix"]) for c in report["cases"] for a in c["arms"].values()}
    require(set(observed) == set(range(len(warmup), total - 1)), "Missing G5.38 timing or audit receipts")
    observed.update(enumerate(warmup))
    observed[total - 1] = loads[0], lengths[0]
    spec = dict(g536_mode="graph", g538_sweep=True, g538_four_streams=four_streams, g538_single_owner=not four_streams)
    for index, row in enumerate(report["execution"]):
        load, length = observed[index]
        trial = dict(index=index, owner=owner, background=load, suffix=length)
        validate_receipt(row, spec, trial, str(index))
        require(row["after"][str(load + 1)]["replays"] == 31, "Wrong G5.38 append decode count")


def review(report):
    """Rebuild the timing table from a transferred summary without the original tokenizer."""
    label = "G538_SMOKE" if report["smoke"] else "G538"
    require(type(report["smoke"]) is bool and report["status"] == f"{label}_REVIEW", "Expected completed G5.38 summary")
    four_streams = report.get("g538_four_streams", False)
    single_owner = report.get("g538_single_owner", False)
    result = summarize(report["cases"], label, four_streams=four_streams, single_owner=single_owner)
    require(
        result["by_background"] == report["by_background"]
        and all(sorted(map(int, b["by_length"])) == report["lengths"] for b in result["by_background"].values()),
        "G5.38 summary differs from the matched timing cases",
    )
    if four_streams or single_owner:
        _single_owner_evidence(report, four_streams)
    return table(result)


if __name__ == "__main__":
    import argparse
    import json
    from pathlib import Path

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("summary", type=Path, help="Decompressed G5.38 summary.json")
    print(review(json.loads(parser.parse_args().summary.read_bytes())))
