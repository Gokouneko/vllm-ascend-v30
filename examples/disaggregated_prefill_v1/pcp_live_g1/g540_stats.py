# SPDX-License-Identifier: Apache-2.0
"""Compare local appends and PCP4 at a fixed owner load while charging all three helpers."""

import re
from collections import Counter, defaultdict
from math import fsum, isclose, isfinite
from statistics import mean, median

import g538_stats
from g1_verify import require
from g5_sweeps import CONTROL_SEED, decoder_budget
from g513_plan import ABBA, BAAB
from g534_stats import REPEATS, TPOT
from g536_config import decode_loads, memory_plan
from g536_verify import validate_receipt
from g537_stats import SLOTS, _metric
from g538_plan import model_len
from g540_client import HELPER_OUTPUT, HELPER_READY
from g540_plan import (
    CONFIRM_BASES,
    CONFIRM_LOADS,
    HOLDOUT_BASES,
    LENGTHS,
    LOADS,
    VALIDATION_BASE,
    VALIDATION_LENGTHS,
    VALIDATION_LOADS,
    check_3072,
    check_seed,
    confirm_order,
    coverage,
    long_helper_order,
)

PEAK = "bg_peak_mean_ms"
TTFT = "append_ttft_ms"


def _streams(arm, owner, count):
    rows = arm["helper_streams"]
    require(isinstance(rows, list) and len(rows) == 3 * count, "Incomplete G5.40 helper load")
    streams = {}
    for r in rows:
        device, index = r["device"], r["index"]
        first, last, before = r["first_ns"], r["last_ns"], r["before"]
        gap, tpot = r["max_gap_ms"], r["tpot_ms"]
        require(
            type(device) is int
            and device >= 0
            and device != owner
            and type(index) is int
            and 0 <= index < count
            and (device, index) not in streams
            and all(isinstance(r[k], str) and r[k] for k in ("prompt_sha256", "output_sha256"))
            and type(before) is int
            and HELPER_READY <= before < HELPER_OUTPUT
            and type(first) is int
            and type(last) is int
            and 0 <= first < last
            and type(tpot) in (float, int)
            and isfinite(tpot)
            and isclose(tpot, (last - first) / 1e6 / (HELPER_OUTPUT - 1))
            and (gap is None or (type(gap) in (float, int) and 0 < gap <= (last - first) / 1e6)),
            "Invalid G5.40 helper stream",
        )
        streams[device, index] = r
    require(len({d for d, _ in streams}) == (3 if count else 0), "Unexpected G5.40 helper membership")
    return streams


def _grid(cases, lengths, helper_loads, smoke, owner_loads, seed_base):
    require(
        all(type(n) is int and n in LENGTHS for n in lengths)
        and helper_loads
        and all(type(n) is int and n in LOADS for n in helper_loads)
        and list(helper_loads) == sorted(set(helper_loads))
        and all(type(c["helper_load"]) is int for c in cases)
        and sorted({c["helper_load"] for c in cases}) == list(helper_loads)
        and len({c["owner"] for c in cases}) == 1,
        "Invalid G5.40 helper grid or owner",
    )
    reference = None
    for n in helper_loads:
        rows = [c for c in cases if c["helper_load"] == n]
        loads, found, _ = g538_stats._validate(
            rows, smoke, single_owner=not smoke, owner_loads=owner_loads, seed_base=seed_base
        )
        require(found == list(lengths), "Incomplete G5.40 length grid")
        orders = {(c["background"], c["suffix"], c["seed"]): c["order"] for c in rows}
        require(reference is None or reference == orders, "Inconsistent G5.40 ABBA/BAAB across helper loads")
        reference = orders
    devices, inputs = set(), defaultdict(set)
    for c in cases:
        for arm in c["arms"].values():
            streams = _streams(arm, c["owner"], c["helper_load"])
            for (device, i), stream in streams.items():
                devices.add(device)
                inputs[c["seed"], device, i].add(stream["prompt_sha256"])
    require(len(devices) == (3 if max(helper_loads) else 0), "G5.40 helper devices changed")
    return loads, {seed for (seed, _, _), hashes in inputs.items() if len(hashes) != 1}


def _average(streams, key):
    values = [r[key] for r in streams]
    return mean(values) if None not in values else None


def _cost(arm, load, stream_sum=fsum):
    # Each stream contributes the same number of inter-token gaps (127).
    # Summed latency is a comparison of user waiting times, not wall-clock throughput.
    rows = arm["helper_streams"]
    totals = dict(all_streams=load * arm["timing"][TPOT] + stream_sum(r["tpot_ms"] for r in rows))
    if rows:
        for device in {r["device"] for r in rows} | {"all"}:
            selected = [r for r in rows if device == "all" or r["device"] == device]
            for k in ("tpot_ms", "max_gap_ms"):
                totals[device, k] = _average(selected, k)
    return dict(timing=totals)


def _outputs(arm):
    return {(r["device"], r["index"]): r["output_sha256"] for r in arm["helper_streams"]}


def _helpers(rows, matched, stream_sum):
    groups, saved = {}, []
    for c in rows:
        if c["seed"] not in matched:
            continue
        costs = {k: _cost(c["arms"][k], c["background"], stream_sum) for k in SLOTS}
        pairs = [(costs[f"native{i}"], costs[f"pcp{i}"]) for i in REPEATS]
        groups[c["seed"]] = pairs
        saved.append(mean(a["timing"]["all_streams"] - b["timing"]["all_streams"] for a, b in pairs))
    net = dict(
        n=len(saved),
        mean=mean(saved) if saved else None,
        median=median(saved) if saved else None,
        positive_seeds=sum(v > 0 for v in saved),
        by_seed={str(seed): v for seed, v in zip(groups, saved)},
    )
    if not rows[0]["helper_load"]:
        return None, net

    def metrics(device):
        return {key: _metric(groups, (device, key)) for key in ("tpot_ms", "max_gap_ms")}

    devices = sorted({r["device"] for r in rows[0]["arms"]["native1"]["helper_streams"]})
    by_device = {str(d): metrics(d) for d in devices}
    worst = max(by_device, key=lambda d: by_device[d]["tpot_ms"]["delta_ms"]["mean"]) if groups else None
    changes = 0
    for c in rows:
        if c["seed"] in groups:
            for i in REPEATS:
                a, b = (_outputs(c["arms"][f"{arm}{i}"]) for arm in ("native", "pcp"))
                changes += sum(a[k] != b[k] for k in a)
    helpers = dict(
        **metrics("all"),
        by_device=by_device,
        worst_device=worst,
        output_pairs=len(groups) * len(REPEATS) * 3 * rows[0]["helper_load"],
        changed=changes,
    )
    return helpers, net


def _check_reuse(case, fixed, answer=False):
    controlled = fixed or answer
    arms = case["arms"]
    for arm in arms.values():
        require(
            ("reuse_prompt_sha256" in arm) == ("append_emitted_reuse_answer" in arm) == controlled
            and arm.get("answer_reuse", False) is answer,
            "Inconsistent G5.40 reuse protocol",
        )
        if controlled:
            require(
                isinstance(arm["reuse_prompt_sha256"], str)
                and re.fullmatch("[0-9a-f]{64}", arm["reuse_prompt_sha256"])
                and type(arm["append_emitted_reuse_answer"]) is bool
                and arm["readback"]["reuse_hit"] == 8192 + case["suffix"],
                "Invalid G5.40 fixed reuse history or KV hit",
            )
    if controlled:
        for key, pair in case["comparisons"].items():
            left, right = (arms[k] for k in key.split("_vs_"))
            matched = pair["same_inputs"]["append"]
            same = matched and left["reuse_prompt_sha256"] == right["reuse_prompt_sha256"]
            # A wrong first answer may change the follow-up. Retain the exclusion and the first-turn failure.
            must_match = fixed or (left["correct"]["append"] and right["correct"]["append"])
            require(
                (not matched or not must_match or same)
                and pair["same_inputs"]["reuse"] is same
                and pair["eligible"]["reuse"] is (same and not (left["reuse_leaked"] or right["reuse_leaked"])),
                "G5.40 controlled reuse disagrees with matched append prompts",
            )


def reuse_breakdown(rows):
    """Separate the intersection from the two single reasons for dropping a paired test."""
    counts = Counter()
    for case in rows:
        for i in REPEATS:
            a, b = (case["arms"][f"{arm}{i}"] for arm in ("native", "pcp"))
            pair = case["comparisons"][f"native{i}_vs_pcp{i}"]
            mismatch = not pair["same_inputs"]["reuse"]
            leaked = a["reuse_leaked"] or b["reuse_leaked"]
            if mismatch:
                counts["both" if leaked else "different"] += 1
            else:
                counts["leaked" if leaked else "matched"] += 1
    return counts


def _cell(rows, matched, missing, smoke, controlled_reuse, stream_sum):
    cell = g538_stats._block(rows, matched, missing)
    scores, timing = cell["paired_scores"], cell["timing"]
    helpers, net = _helpers(rows, matched, stream_sum)
    flags, blockers = set(), set()
    if len(matched) != len(rows):
        blockers.add("different_inputs")
    if missing or (helpers and helpers["max_gap_ms"]["missing_seeds"]):
        flags.add("incomplete_windows")
    if helpers and helpers["changed"]:
        flags.add("helper_outputs_changed")
    if any(not p["same_outputs"] for c in rows for p in c["comparisons"].values()):
        flags.add("trajectory_changed")
    if scores["append"]["both_correct"] != len(rows) * len(REPEATS):
        blockers.add("append_not_all_correct")
    if scores["reuse"]["excluded"]:
        flags.add("reuse_excluded")
        if controlled_reuse:
            blockers.add("fixed_reuse_incomplete")
    if not scores["reuse"]["n"] or scores["reuse"]["both_correct"] != scores["reuse"]["n"]:
        blockers.add("reuse_not_all_correct")
    if not smoke and matched:
        for key, metric in (("owner", timing[TPOT]), ("ttft", timing[TTFT])):
            if metric["delta_ms"]["mean"] >= 0 or metric["delta_ms"]["faster_seeds"] < 5:
                blockers.add(f"{key}_gain_not_consistent")
        if net["mean"] <= 0 or net["positive_seeds"] < 5:
            blockers.add("net_gain_not_consistent")
    cell.update(
        helpers=helpers,
        net_saved_stream_ms_per_token=net,
        timing_candidate=None if smoke else not blockers,
        review_reasons=sorted(flags | blockers),
        candidate_blockers=sorted(blockers),
    )
    return cell


def summarize(
    cases,
    label="G540",
    *,
    lengths,
    helper_loads,
    owner_loads=None,
    fixed_reuse=False,
    answer_reuse=False,
    seed_base=CONTROL_SEED,
    stream_sum=fsum,
):
    require(label in ("G540", "G540_SMOKE"), "Expected G5.40")
    require(
        type(fixed_reuse) is bool and type(answer_reuse) is bool and not (answer_reuse and fixed_reuse),
        "Invalid G5.40 reuse mode",
    )
    for case in cases:
        _check_reuse(case, fixed_reuse, answer_reuse)
    smoke = label == "G540_SMOKE"
    check_seed(seed_base, smoke, answer_reuse, owner_loads, helper_loads, lengths)
    loads, different = _grid(cases, lengths, helper_loads, smoke, owner_loads, seed_base)
    reasons = {"smoke_only" if smoke else "diagnostic_only"}
    result = {}
    for load in loads:
        rows = [c for c in cases if c["background"] == load]
        # Keep a common set of seeds across *all* helper loads and lengths at this owner load.
        matched, excluded, missing = g538_stats._matched(rows)
        matched -= different
        missing &= matched
        if different:
            reasons.add("different_helper_inputs")
        by_helper = {}
        for count in helper_loads:
            cells = {}
            for length in lengths:
                selected = [c for c in rows if c["helper_load"] == count and c["suffix"] == length]
                cell = _cell(selected, matched, missing, smoke, fixed_reuse or answer_reuse, stream_sum)
                reasons.update(f"bg{load}_h{count}_u{length}_{r}" for r in cell["review_reasons"])
                cells[str(length)] = cell
            by_helper[str(count)] = dict(
                by_length=cells,
                candidate_lengths=None if smoke else [int(k) for k, cell in cells.items() if cell["timing_candidate"]],
            )
        result[str(load)] = dict(
            matched_seeds=sorted(matched),
            excluded_seeds=excluded,
            different_helper_seeds=sorted(different),
            missing_window_seeds=sorted(missing),
            by_helper_load=by_helper,
        )
    return dict(
        status=f"{label}_REVIEW",
        review_reasons=sorted(reasons),
        by_background=result,
        cases=cases,
        fixed_reuse=fixed_reuse,
        **({"answer_reuse": True} if answer_reuse else {}),
        **({"seed_base": seed_base} if seed_base != CONTROL_SEED else {}),
    )


def _pair(metric):
    if not metric or not metric["n"]:
        return "-"
    ms = metric["mean_ms"]
    return f"{ms['native']:.3f}/{ms['pcp']:.3f}"


def impact(report):
    """Split the net saving into one append-window peak per stream and the remaining gaps."""
    lines = [
        "Background streams only. Positive gain means faster with PCP4. TPOT in ms/token.",
        "Owner saving - helper cost = peak saving + other saving = net (stream-ms/token).",
        "owner  per-helper  tokens  all TPOT local/PCP4     gain   owner saving  helper cost    peak    other      net",
    ]
    for load, block in report["by_background"].items():
        for count, group in block["by_helper_load"].items():
            for length, cell in group["by_length"].items():
                net = cell["net_saved_stream_ms_per_token"]
                prefix = f"{load:>5} {count:>11} {length:>7}"
                if not net["n"]:
                    lines.append(f"{prefix}   no matched inputs")
                    continue
                owner, helpers = cell["timing"], cell["helpers"]
                o, h = int(load), 3 * int(count)
                local, pcp = (
                    (o * owner[TPOT]["mean_ms"][mode] + (h * helpers["tpot_ms"]["mean_ms"][mode] if h else 0)) / (o + h)
                    for mode in ("native", "pcp")
                )
                saving = -o * owner[TPOT]["delta_ms"]["mean"]
                cost = h * helpers["tpot_ms"]["delta_ms"]["mean"] if h else 0
                split = "       -        -"
                if owner[PEAK]["n"] == net["n"] and (not h or helpers["max_gap_ms"]["n"] == net["n"]):
                    peak = -o * owner["bg_peak_contribution_ms"]["delta_ms"]["mean"]
                    if h:
                        peak -= h * helpers["max_gap_ms"]["delta_ms"]["mean"] / (HELPER_OUTPUT - 1)
                    split = f"{peak:+8.2f} {net['mean'] - peak:+8.2f}"
                lines.append(
                    f"{prefix} {local:>11.3f}/{pcp:<7.3f} {100 * (local - pcp) / local:+7.2f}%"
                    f" {saving:+14.2f} {cost:+12.2f} {split} {net['mean']:+8.2f}"
                )
    return "\n".join(lines)


def helper_impact(report):
    """Use the same matched inputs as the group estimate. A worker pause is not an output gap."""
    pauses = defaultdict(list)
    for case in report["cases"]:
        owner, count, tokens = case["background"], case["helper_load"], case["suffix"]
        if case["seed"] not in report["by_background"][str(owner)]["matched_seeds"]:
            continue
        for i in REPEATS:
            for probe in case["arms"][f"pcp{i}"]["helper_probes"]:
                pauses[owner, count, tokens, probe["device"]].append(probe["pause_ms"])
    lines = [
        "Per-helper stream TPOT (ms/token). Positive delta = extra time with PCP4.",
        "Peak and other contributions sum to delta. Pause is the mean PCP4 worker handoff in ms.",
        "owner per-helper tokens card seeds TPOT-B1/PCP4 delta peak other pause",
    ]
    for owner, block in report["by_background"].items():
        for count, group in block["by_helper_load"].items():
            for tokens, cell in group["by_length"].items():
                if not cell["helpers"]:
                    continue
                for card, stats in cell["helpers"]["by_device"].items():
                    tpot, gap = stats["tpot_ms"], stats["max_gap_ms"]
                    prefix = f"{owner} {count} {tokens} D{card}"
                    if not tpot["n"]:
                        lines.append(f"{prefix} no matched inputs")
                        continue
                    delta = tpot["delta_ms"]["mean"]
                    split = "- -"
                    if gap["n"] == tpot["n"]:
                        peak = gap["delta_ms"]["mean"] / (HELPER_OUTPUT - 1)
                        split = f"{peak:+.3f} {delta - peak:+.3f}"
                    values = pauses[int(owner), int(count), int(tokens), int(card)]
                    require(len(values) == len(REPEATS) * tpot["n"], "Missing matched helper pauses")
                    lines.append(f"{prefix} {tpot['n']} {_pair(tpot)} {delta:+.3f} {split} {mean(values):.3f}")
    return "\n".join(lines)


def seed_impact(report):
    """Show how much each matched seed affects the TPOT gain, without changing the decision."""
    lines = [
        "Matched background streams only. Positive gain means faster with PCP4. TPOT in ms/token.",
        "Last column recomputes the cell gain without this seed. Wins count paired repeats.",
        "owner per-helper tokens seed order all-TPOT-B1/PCP4 gain wins gain-without-seed",
    ]
    groups = defaultdict(list)
    for case in report["cases"]:
        key = (case["background"], case["helper_load"], case["suffix"])
        groups[key].append(case)
    for (o, h, length), cases in sorted(groups.items()):
        prefix = f"{o:>5} {h:>10} {length:>6}"
        matched = report["by_background"][str(o)]["matched_seeds"]
        if not matched:
            lines.append(f"{prefix} no matched inputs")
            continue
        rows = []
        for case in sorted(cases, key=lambda row: row["seed"]):
            if case["seed"] not in matched:
                continue
            costs = {slot: _cost(case["arms"][slot], o)["timing"]["all_streams"] for slot in SLOTS}
            local, pcp = (mean(costs[f"{arm}{i}"] for i in REPEATS) / (o + 3 * h) for arm in ("native", "pcp"))
            wins = sum(costs[f"native{i}"] > costs[f"pcp{i}"] for i in REPEATS)
            rows.append((case["seed"], case["order"], local, pcp, wins))
        for seed, order, local, pcp, wins in rows:
            others = [row for row in rows if row[0] != seed]
            without = "-"
            if others:
                a, b = (mean(row[i] for row in others) for i in (2, 3))
                without = f"{100 * (a - b) / a:+.3f}%"
            lines.append(
                f"{prefix} {seed} {order} {local:>8.3f}/{pcp:<8.3f} {100 * (local - pcp) / local:+.3f}%"
                f" {wins}/{len(REPEATS)} {without}"
            )
    return "\n".join(lines)


def table(report):
    cases = report["cases"]
    lengths = sorted({c["suffix"] for c in cases})
    owners = sorted({c["background"] for c in cases})
    helpers_per_card = sorted({c["helper_load"] for c in cases})
    lines = [
        coverage(lengths, owners, helpers_per_card),
        "G5.40  local/PCP4  TPOT in ms/token, peak and TTFT in ms, net saved in stream-ms/token",
        "Helper delta/break-even: actual mean PCP4 minus local TPOT per helper stream / value at zero net saving.",
        "KV prepared before background load. Prep+TTFT adds both intervals. Check review_reasons before use.",
        "owner  per-helper  tokens     owner TPOT       owner peak      helper TPOT     helper peak"
        "      append TTFT        prep+TTFT       worst D TPOT  helper delta/break-even"
        "      net   positive seeds  timing",
    ]
    for load, block in report["by_background"].items():
        for count, group in block["by_helper_load"].items():
            for length, cell in group["by_length"].items():
                costs, owner, helpers = cell["net_saved_stream_ms_per_token"], cell["timing"], cell["helpers"]
                prefix = f"{load:>5} {count:>11} {length:>7}"
                if not costs["n"]:
                    lines.append(f"{prefix}   no matched inputs")
                    continue
                worst = "-"
                helper_cost = "-"
                if helpers:
                    d = helpers["worst_device"]
                    worst = f"D{d} {_pair(helpers['by_device'][d]['tpot_ms'])}"
                    # Use the actual paired owner gain at this load, never an idle-helper baseline.
                    gain = -int(load) * owner[TPOT]["delta_ms"]["mean"]
                    limit = gain / (3 * int(count))
                    helper_cost = f"{helpers['tpot_ms']['delta_ms']['mean']:+.3f}/{limit:+.3f}"
                status = {True: "candidate", False: "review", None: "smoke"}[cell["timing_candidate"]]
                lines.append(
                    f"{prefix} {_pair(owner[TPOT]):>15} {_pair(owner[PEAK]):>15}"
                    f" {_pair(helpers and helpers['tpot_ms']):>15} {_pair(helpers and helpers['max_gap_ms']):>15}"
                    f" {_pair(owner[TTFT]):>16} {_pair(owner['warm_plus_ttft_ms']):>16}"
                    f" {worst:>19} {helper_cost:>24} {costs['mean']:+8.3f}"
                    f" {costs['positive_seeds']}/{costs['n']}             {status}"
                )
    if report["status"] == "G540_REVIEW":
        lines.append("PCP4 candidate lengths in tokens by owner and per-helper decode load (tested points only)")
        for load in owners:
            by_helper = report["by_background"][str(load)]["by_helper_load"]
            cells = []
            for n in helpers_per_card:
                selected = by_helper[str(n)]["candidate_lengths"]
                cells.append(f"helper={n} [{', '.join(map(str, selected))}]")
            lines.append(f"owner={load}  " + "  ".join(cells))
    protocol = "fixed follow-up" if report.get("fixed_reuse") else "conversation"
    if report.get("answer_reuse"):
        protocol = "generated answer only"
    lines.append(f"Reuse ({protocol}): owner / per-helper / tokens, both correct / comparable, exclusions by cause")
    groups = defaultdict(list)
    for case in cases:
        groups[case["background"], case["helper_load"], case["suffix"]].append(case)
    for (load, count, length), rows in sorted(groups.items()):
        reasons = reuse_breakdown(rows)
        block = report["by_background"][str(load)]["by_helper_load"][str(count)]["by_length"][str(length)]
        score = block["paired_scores"]["reuse"]
        outcome = f"{score['both_correct']}/{score['n']}" if score["n"] else "no comparable pairs"
        lines.append(
            f"{load}/{count}/{length}  {outcome}  "
            f"comparable={score['n']} excluded={score['excluded']} both_wrong={score['both_wrong']} "
            f"lost={score['lost']} gained={score['gained']}  "
            f"different input only={reasons['different']}  leaked answer only={reasons['leaked']}  "
            f"both={reasons['both']}"
        )
    execution = report.get("execution")
    if execution and "npu_memory" in execution[0]:
        free = min(row["npu_memory"]["free_bytes"] for row in execution)
        peak = max(row["npu_memory"]["peak_allocated_bytes"] for row in execution)
        lines.append(
            f"Owner after background drain: min free={free / 2**20:.1f} MiB, "
            f"worker peak allocated={peak / 2**20:.1f} MiB"
        )
    if report.get("seed_base") in HOLDOUT_BASES:
        base = report["seed_base"]
        lines.extend((f"Holdout timing seeds {base + 1}..{base + 6}", impact(report)))
    return "\n".join(lines)


def _check_holdout(report, base):
    require(
        all(c["seed"] == base for c in report["warmup"]) and report["drain"][0]["seed"] == base + 7,
        "Wrong G5.40 holdout warmup or drain seed",
    )
    # Check the observed order, including trial indices, independently of the schedule generator.
    if report.get("lengths") == [8192]:
        lengths, loads = (8192,), tuple(report["helper_loads"])
    elif report.get("g540_match_3h"):
        lengths, loads = (3072,), (4, 5)
    else:
        lengths, loads = (VALIDATION_LENGTHS, VALIDATION_LOADS) if base == VALIDATION_BASE else ((4096,), CONFIRM_LOADS)
    expected = []
    for i in range(1, 7):
        for length in lengths if i % 2 else lengths[::-1]:
            expected.extend((i, length, h) for h in confirm_order(i, loads))
    require(len(report["cases"]) == len(expected), "Incomplete G5.40 holdout")
    for case, (i, length, h) in zip(report["cases"], expected):
        reverse = base == CONFIRM_BASES[1] or report.get("g540_reverse_arms", False)
        native_first = ((i + lengths.index(length)) % 2 == 1) != reverse
        slots = sorted(case["arms"], key=lambda key: case["arms"][key]["index"])
        require(
            (case["iteration"], case["suffix"], case["helper_load"]) == (i, length, h)
            and case["order"] == ("ABBA" if native_first else "BAAB")
            and tuple(slots) == (*(ABBA if native_first else BAAB), "audit"),
            "Wrong G5.40 holdout helper or timing order",
        )


def _receipts(report):
    """Bind every archived arm to the owner graph and to all active helper workers."""
    devices, memory, smoke = report["devices"], report["memory"], report["smoke"]
    owner = devices[-1]
    owner_loads = list(decode_loads(smoke, report.get("owner_loads")))
    cells = len(report["lengths"]) * len(report["helper_loads"]) * len(owner_loads)
    cases = cells * (1 if smoke else 6)
    count = 3 * cells + 5 * cases + 1
    require(
        len(set(devices)) == len(devices) == 4
        and report["trials"] == len(report["execution"]) == count
        and report["warmup_trials"] == 3 * len(report["warmup"]) == 3 * cells
        and report["timing_trials"] == 4 * cases
        and report["audit_trials"] == len(report["cases"]) == cases
        and report["pcp_trials"] == 2 * cells + 3 * cases + 1
        and report["drain_trials"] == len(report["drain"]) == report["groups_closed"] == 1,
        "Incomplete G5.40 archive",
    )
    match_3h = report.get("g540_match_3h", False)
    base = report.get("seed_base", CONTROL_SEED)
    reverse = report.get("g540_reverse_arms", False)
    require(type(reverse) is bool and (not reverse or base == VALIDATION_BASE), "Unexpected G5.40 timing reversal")
    if match_3h:
        check_3072(base, smoke, report.get("answer_reuse"), owner_loads, report["helper_loads"], report["lengths"])
    if 8192 in report["lengths"]:
        require(
            report.get("max_model_len") == report["checkpoint"].get("checked_max_len") == model_len(report["lengths"]),
            "Missing G5.40 long-context capacity check",
        )
    long_grid = len(owner_loads) == 1 and long_helper_order(report["lengths"], report["helper_loads"])
    if match_3h or base in HOLDOUT_BASES or (long_grid and not smoke):
        _check_holdout(report, base)
    budget = decoder_budget(report["lengths"], owner_loads, match_3h=match_3h)
    require(report["budget"] == budget, "Wrong G5.40 decoder token budget")
    spec = dict(
        g536_mode="graph",
        g538_sweep=True,
        g535_smoke=smoke,
        owner_loads=owner_loads,
        g540_load=True,
        budget=budget,
        lengths=report["lengths"],
    )
    jobs = []
    for c in (*report["warmup"], *report["cases"], *report["drain"]):
        require(c["owner"] == owner, "G5.40 owner changed")
        load, n = c["background"], c["helper_load"]
        expected = set(devices[:-1]) if n else set()
        for arm in sorted(c["arms"].values(), key=lambda entry: entry["index"]):
            index = arm["index"]
            require(index == len(jobs), "Missing or reordered G5.40 execution")
            job = dict(index=index, owner=owner, suffix=c["suffix"], background=load, g538_sweep=True, g540_load=True)
            if match_3h:
                job["g540_match_3h"] = True
            graph = validate_receipt(report["execution"][index], spec, job, str(index))
            require(graph["after"][str(load + 1)]["replays"] == 31, "Missing G5.40 replay")
            jobs.append(job)
            streams = _streams(arm, owner, n)
            probes = arm["helper_probes"]
            start, end = arm["append_window_ns"]
            require(
                len(probes) == len(expected)
                and {p["device"] for p in probes} == {d for d, _ in streams} == expected
                and start < end
                and isclose((end - start) / 1e6, arm["timing"][TTFT]),
                "Wrong G5.40 helper membership or append clock",
            )
            for p in probes:
                begin, resume = p["start_ns"], p["resume_ns"]
                require(
                    p["decode_steps_before"] > 0
                    and begin <= resume
                    and isclose((resume - begin) / 1e6, p["pause_ms"])
                    and all(
                        r["first_ns"] < start < end < r["last_ns"] and r["first_ns"] <= begin <= resume <= r["last_ns"]
                        for (d, _), r in streams.items()
                        if d == p["device"]
                    ),
                    "Wrong G5.40 overlap or helper handoff",
                )
    require(memory == memory_plan(jobs, memory["hccl_mb"]), "Wrong G5.40 KV budget")


def _legacy_sum(values):
    # Older reports used Python's sum(), which added floats sequentially before 3.12.
    total = 0.0
    for value in values:
        total += value
    return total


def review(report):
    """Rebuild the decision table from the compact summary, without model weights."""
    require(type(report["smoke"]) is bool, "Invalid G5.40 profile")
    label = "G540_SMOKE" if report["smoke"] else "G540"
    fixed = report.get("fixed_reuse", False)
    answer = report.get("answer_reuse", False)
    options = dict(
        lengths=report["lengths"],
        helper_loads=report["helper_loads"],
        owner_loads=report.get("owner_loads"),
        fixed_reuse=fixed,
        answer_reuse=answer,
        seed_base=report.get("seed_base", CONTROL_SEED),
    )
    rebuilt = summarize(report["cases"], label, **options)
    if report["by_background"] != rebuilt["by_background"]:
        # Require an exact match of one complete reconstruction, including all decisions.
        rebuilt = summarize(report["cases"], label, stream_sum=_legacy_sum, **options)
    require(
        all(report[k] == rebuilt[k] for k in ("by_background", "review_reasons", "status")),
        "G5.40 summary differs from the paired cases",
    )
    for case in (*report["warmup"], *report["drain"]):
        _check_reuse(case, fixed, answer)
    _receipts(report)
    return table(dict(rebuilt, execution=report["execution"]))


if __name__ == "__main__":
    import argparse
    import json
    from pathlib import Path

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("summary", type=Path, help="Decompressed G5.40 summary.json")
    parser.add_argument("--impact", action="store_true", help="Show the combined background TPOT and peak breakdown")
    parser.add_argument("--seeds", action="store_true", help="Append per-seed group TPOT and leave-one-out gains")
    parser.add_argument("--helpers", action="store_true", help="Append per-device TPOT, gap contributions and pauses")
    args = parser.parse_args()
    data = json.loads(args.summary.read_bytes())
    checked = review(data)
    print(impact(data) if args.impact else checked)
    if args.helpers:
        print(helper_impact(data))
    if args.seeds:
        print(seed_impact(data))
