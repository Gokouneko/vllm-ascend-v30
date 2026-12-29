# SPDX-License-Identifier: Apache-2.0
"""Measure repeated append interference in one uninterrupted background decode."""

from collections import Counter, defaultdict
from math import isclose, isfinite
from statistics import mean, median

from g1_verify import require
from g2_metrics import _stream
from g537_plan import APPEND_OUTPUT, BG_INPUT, BG_OUTPUT, COUNTS, LOADS, milestones

GAPS = BG_OUTPUT - 1
SLOTS = ("native1", "pcp1", "pcp2", "native2")
WINDOWS = ("peak_ms", "peak_share_ms", "other_share_ms", "pre16_ms")
METRICS = ("tpot_ms", "ttft_ms", "mixed_ms", "warm_ms", *WINDOWS)


def _streams(rows, turn, prompt, output):
    for i, row in enumerate(rows):
        require(
            row["turn"] == turn
            and type(row["index"]) is int
            and row["index"] == i
            and row["prompt_tokens"] == prompt
            and row["n_tokens"] == output,
            f"Unexpected G5.37 {turn} stream {i}",
        )
        yield _stream(row)


def _partition(intervals, appends):
    """Assign one complete, distinct inter-token gap per TTFT, including straddling gaps."""
    before = [b - a for a, b in intervals if b <= appends[0]["send_ns"]]
    require(len(before) >= 16, "Insufficient G5.37 pre-injection baseline")
    peaks = {}
    for event in appends:
        candidates = [
            (i, b - a) for i, (a, b) in enumerate(intervals) if a < event["first_ns"] and b > event["send_ns"] and b > a
        ]
        require(candidates, "No interval overlaps the append TTFT")
        index, width = max(candidates, key=lambda pair: pair[1])
        require(index not in peaks, "Two append events share the same peak interval")
        peaks[index] = width / 1e6
    rest = sum(b - a for i, (a, b) in enumerate(intervals) if i not in peaks)
    return list(peaks.values()), rest / GAPS / 1e6, mean(before[-16:]) / 1e6


def measure(background, appends):
    """Use first/last token timestamps. Never spread a merged SSE chunk over synthetic token times."""
    require(len(background) in LOADS and len(appends) in COUNTS, "Unexpected G5.37 load")
    targets = milestones(len(appends))
    bg = list(_streams(background, "bg", BG_INPUT, BG_OUTPUT))
    events = []
    for i, (info, _) in enumerate(_streams(appends, "append", 12288, APPEND_OUTPUT)):
        send, first = appends[i]["send_ns"], appends[i]["first_ns"]
        require(send < first and (not i or appends[i - 1]["done_ns"] <= send), "Invalid or overlapping appends")
        require(all(r["first_ns"] < send < first < r["last_ns"] for r in background), "Incomplete background coverage")
        progress = [sum(n for t, n in r["chunks"] if t < send) for r in background]
        limit = targets[i + 1] if i + 1 < len(targets) else BG_OUTPUT
        require(targets[i] <= min(progress) <= max(progress) < limit, "Missed G5.37 injection window")
        events.append(
            dict(
                index=i,
                target=targets[i],
                min_before=min(progress),
                max_before=max(progress),
                ttft_ms=info["ttft_ms"],
                merged_chunks=info["merged_chunks"],
                peak_ms=None,
            )
        )

    result = dict(
        events=events,
        tpot_ms=mean(info["tpot_ms"] for info, _ in bg),
        ttft_ms=mean(ev["ttft_ms"] for ev in events),
        merged_bg_chunks=sum(info["merged_chunks"] for info, _ in bg),
        peak_ms=None,
        peak_share_ms=None,
        other_share_ms=None,
        pre16_ms=None,
    )
    if result["merged_bg_chunks"]:
        # Observed TPOT and TTFT remain usable. A chunk boundary cannot certify a per-token peak.
        return result

    streams = [_partition(intervals, appends) for _, intervals in bg]
    for i, event in enumerate(events):
        event["peak_ms"] = mean(peaks[i] for peaks, _, _ in streams)
    result.update(
        peak_ms=mean(e["peak_ms"] for e in events),
        peak_share_ms=sum(e["peak_ms"] for e in events) / GAPS,
        other_share_ms=mean(other for _, other, _ in streams),
        # Only the first send has an uncontaminated pre-injection window.
        pre16_ms=mean(pre for _, _, pre in streams),
    )
    require(
        isclose(result["tpot_ms"], result["peak_share_ms"] + result["other_share_ms"], abs_tol=1e-8),
        "G5.37 background intervals do not reproduce TPOT",
    )
    return result


def _metric(groups, key):
    """Average both repeats and all owners within each shared seed before comparing seeds."""
    centers, missing, pair_diffs = [], [], []
    for seed, pairs in groups.items():
        values = [(a["timing"][key], b["timing"][key]) for a, b in pairs]
        if any(x is None for pair in values for x in pair):
            missing.append(seed)
            continue
        pair_diffs.extend(b - a for a, b in values)
        centers.append(tuple(map(mean, zip(*values))))
    diffs = [b - a for a, b in centers]
    native, pcp = map(mean, zip(*centers)) if centers else (None, None)
    return dict(
        n=len(centers),
        pairs=len(pair_diffs),
        missing_seeds=sorted(missing),
        mean_ms=dict(native=native, pcp=pcp),
        delta_ms=dict(
            mean=mean(diffs) if diffs else None,
            median=median(diffs) if diffs else None,
            faster_pairs=sum(d < 0 for d in pair_diffs),
            faster_seeds=sum(d < 0 for d in diffs),
        ),
        change_pct=100 * (pcp - native) / native if native else None,
    )


def _record_score(counts, x, y):
    counts["n"] += 1
    if x == y:
        counts["both_correct" if x else "both_wrong"] += 1
    else:
        counts["lost" if x else "gained"] += 1


def _scores(pairs):
    """Score all directly matched repeats, even if another owner prevented a pooled timing estimate."""
    scores = Counter(n=0, excluded=0, both_correct=0, both_wrong=0, lost=0, gained=0, changed=0)
    reuse = scores.copy() if "reuse_input" in pairs[0][0] else None
    background = Counter(n=0, excluded=0, changed=0)
    matched_pairs = 0
    for a, b in pairs:
        if a["append_inputs"] != b["append_inputs"] or a["background_inputs"] != b["background_inputs"]:
            scores["excluded"] += a["injections"]
            background["excluded"] += a["background"]
            if reuse is not None:
                reuse["excluded"] += 1
            continue
        matched_pairs += 1
        for x, y in zip(a["append_correct"], b["append_correct"]):
            _record_score(scores, x, y)
        if reuse is not None:
            if a["reuse_input"] != b["reuse_input"] or a["reuse_leaked"] or b["reuse_leaked"]:
                reuse["excluded"] += 1
            else:
                _record_score(reuse, a["reuse_correct"], b["reuse_correct"])
                reuse["changed"] += a["reuse_output"] != b["reuse_output"]
        background["n"] += a["background"]
        for name, counts in (("append_outputs", scores), ("background_outputs", background)):
            counts["changed"] += sum(x != y for x, y in zip(a[name], b[name]))
    return dict(
        matched_pairs=matched_pairs,
        excluded_pairs=len(pairs) - matched_pairs,
        append=dict(scores),
        **({"reuse": dict(reuse)} if reuse is not None else {}),
        background=dict(background),
    )


def _block(cases):
    pairs = defaultdict(list)
    for (seed, _), slots in sorted(cases.items()):
        require(set(slots) == set(SLOTS), "Incomplete G5.37 timing repeats")
        pairs[seed].extend((slots[f"native{i}"], slots[f"pcp{i}"]) for i in (1, 2))
    owners = {owner for _, owner in cases}
    require(all(len(group) == 2 * len(owners) for group in pairs.values()), "Missing G5.37 owner")
    excluded = {}
    for seed, group in pairs.items():
        different = [
            key for key in ("append_inputs", "background_inputs") if len({tuple(r[key]) for p in group for r in p}) > 1
        ]
        if different:
            excluded[str(seed)] = different
    matched = {seed: group for seed, group in pairs.items() if str(seed) not in excluded}
    timing = {key: _metric(matched, key) for key in METRICS}
    missing = timing["peak_ms"]["missing_seeds"]
    if missing:
        # Keep a full TPOT comparison on exactly the seeds used in the peak decomposition.
        timing["partition_tpot_ms"] = _metric({s: group for s, group in matched.items() if s not in missing}, "tpot_ms")
    return dict(
        matched_seeds=sorted(matched),
        excluded_seeds=excluded,
        timing=timing,
        paired_scores=_scores([p for group in pairs.values() for p in group]),
    )


def _vs_once(once, repeated, eligible):
    """Compare PCP minus native at two frequencies on the same inputs and owners."""
    pairs = []
    matched = []
    for seed in sorted(eligible):
        keys = {key for key in once if key[0] == seed}
        if keys != {key for key in repeated if key[0] == seed}:
            continue
        if any(
            a["background_inputs"] != b["background_inputs"] or a["append_inputs"][0] != b["append_inputs"][0]
            for key in keys
            for slot in SLOTS
            for a, b in [(once[key][slot], repeated[key][slot])]
        ):
            continue
        matched.append(seed)
        pairs.append(
            tuple(
                mean(
                    cell[key][f"pcp{i}"]["timing"]["tpot_ms"] - cell[key][f"native{i}"]["timing"]["tpot_ms"]
                    for key in sorted(keys)
                    for i in (1, 2)
                )
                for cell in (once, repeated)
            )
        )
    return dict(
        matched_seeds=matched,
        excluded_seeds=sorted({seed for seed, _ in (*once, *repeated)} - set(matched)),
        once_delta_ms=mean(a for a, _ in pairs) if pairs else None,
        repeated_delta_ms=mean(b for _, b in pairs) if pairs else None,
        delta_change_ms=mean(b - a for a, b in pairs) if pairs else None,
        improved_seeds=sum(b < a for a, b in pairs),
    )


def summarize(rows):
    """Pair by load, frequency, input seed and physical initiator. Never time audits or warm-ups."""
    cells = defaultdict(dict)
    has_reuse = None
    for r in rows:
        slot = r["slot"]
        if slot not in SLOTS or r.get("warmup"):
            continue
        bg, k = r["background"], r["injections"]
        require(type(bg) is int and bg in LOADS and type(k) is int and k in COUNTS, "Invalid G5.37 cell")
        for prefix, n in (("append", k), ("background", bg)):
            for key in ("inputs", "outputs"):
                ids = r[f"{prefix}_{key}"]
                require(
                    isinstance(ids, list) and len(ids) == n and all(isinstance(s, str) and s for s in ids),
                    "Missing G5.37 digests",
                )
        quality = r["append_correct"]
        require(len(quality) == k and all(type(q) is bool for q in quality), "Missing G5.37 quality scores")
        if has_reuse is None:
            has_reuse = "reuse_input" in r
        require(("reuse_input" in r) == has_reuse, "Missing G5.37 reuse comparison")
        if has_reuse:
            require(
                all(isinstance(r.get(key), str) and r[key] for key in ("reuse_input", "reuse_output"))
                and all(type(r.get(key)) is bool for key in ("reuse_leaked", "reuse_correct")),
                "Missing G5.37 reuse evidence",
            )
        t = r["timing"]
        for key in METRICS:
            value = t[key]
            require(
                (value is None and key in WINDOWS) or (type(value) in (float, int) and isfinite(value) and value >= 0),
                f"Invalid G5.37 {key}",
            )
        require(len({t[key] is None for key in WINDOWS}) == 1, "Incomplete G5.37 partition")
        if t["peak_ms"] is not None:
            require(
                isclose(t["peak_ms"] * k / GAPS, t["peak_share_ms"], abs_tol=1e-8)
                and isclose(t["peak_share_ms"] + t["other_share_ms"], t["tpot_ms"], abs_tol=1e-8),
                "Inconsistent G5.37 TPOT decomposition",
            )
        slots = cells[bg, k].setdefault((r["seed"], r["owner"]), {})
        require(slot not in slots, "Duplicate G5.37 timing slot")
        slots[slot] = r

    require(cells, "No timed G5.37 cells")
    result = {}
    for (bg, k), cases in sorted(cells.items()):
        cell = _block(cases)
        if len({o for _, o in cases}) > 1:
            cell["by_owner"] = {
                str(owner): _block({key: v for key, v in cases.items() if key[1] == owner})
                for owner in sorted({o for _, o in cases})
            }
        col = result.setdefault(str(bg), {})
        if k != 1 and "1" in col:
            eligible = set(cell["matched_seeds"]).intersection(col["1"]["matched_seeds"])
            cell["tpot_vs_once"] = _vs_once(cells[bg, 1], cases, eligible)
        col[str(k)] = cell
    return dict(by_background=result)
