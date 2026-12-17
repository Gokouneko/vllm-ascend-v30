# SPDX-License-Identifier: Apache-2.0
"""Compare validated G4R decode rows within each path, across paths and against native replays."""

from __future__ import annotations

from collections import Counter
from itertools import combinations

from g3_accuracy import compare_stream
from g4_plan import R_STAGES
from g32_plan import FOCUS
from g34_verify import _later


def _contrast(pairs, n):
    """Keep the original pair indices so repeated measurements can be joined on both paths."""
    stats = dict(
        pairs=len(pairs),
        comparisons=n * len(pairs),
        aligned=0,
        excluded=Counter(),
        changed=0,
        output_changed=0,
        state_changed=0,
        later_changed=0,
        later_unavailable=0,
        first_stage=Counter(),
    )
    aligned = [{} for _ in range(n)]
    for key, (left, right) in pairs.items():
        for stream, rows in enumerate(aligned):
            diff = compare_stream(left, right, R_STAGES, stream, check_repeat=False)
            if diff["excluded"]:
                stats["excluded"][diff["excluded"]] += 1
                continue
            stats["aligned"] += 1
            first = diff["first_stage"]
            stage = None
            if first:
                stage = f"{first['layer']}.{first['field']}"
                stats["first_stage"][stage] += 1
            output = diff["first_output"] is not None
            state = not diff["same_hidden"] or diff["first_written"] is not None
            later = _later(left, right, diff["first_output"])["hidden"] if stream == FOCUS else None
            stats["output_changed"] += output
            stats["state_changed"] += state
            stats["later_changed"] += type(later) is int
            stats["later_unavailable"] += later == "unavailable"
            changed = output or state or first is not None or type(later) is int
            stats["changed"] += changed
            rows[key] = dict(changed=changed, stage=stage, first=first, complete=later != "unavailable")
    stats["missing_streams"] = [s for s, r in enumerate(aligned) if not r]
    return stats, aligned


def _stable_peers(index, controls):
    """All alignable repetitions of this stream with this input and KV must agree."""
    peers = set()
    for (i, j), diff in controls.items():
        if index in (i, j):
            if diff["changed"] or not diff["complete"]:
                return set()
            peers.add(j if index == i else i)
    return peers


def _repeatable(rows, native, candidate):
    # Require at least two original, changed pairs in the same input/history group.
    changed = {k for k, row in rows.items() if row["changed"] and row["complete"]}
    return any(changed & _stable_peers(k, native) & _stable_peers(k, candidate) for k in changed)


def _replay_counts(names, candidate_replay):
    return dict(
        eligible=0,
        skipped=Counter(),
        matches=dict.fromkeys(names, 0),
        candidate_replay=candidate_replay,
        same_shape_matches=None if candidate_replay is None else 0,
    )


def _check_replay(report, pair, stream, first):
    """Compare the final output at the first differing layer, using each run's own physical slot."""
    field, index = first["field"], first["layer"]
    if field == "o_out":
        op = "o"
    elif field in ("gate_up_out", "down_in", "down_out", "mlp_out"):
        op = "mlp"
    else:
        return
    output = f"{op}_out"
    counts = report[output]
    i, j = (row["mixed"][stream]["slots"][0] for row in pair)
    native, candidate = (row["trace"]["layers"][index] for row in pair)
    replay = pair[0]["trace"]["replay"]
    if native[f"{op}_in"][i] != candidate[f"{op}_in"][j]:
        counts["skipped"]["different_input"] += 1
    elif replay[f"repeat_{op}"][index][i] != native[output][i]:
        counts["skipped"]["unstable_repeat"] += 1
    elif native[output][i] == candidate[output][j]:
        counts["skipped"]["same_output"] += 1
    else:
        counts["eligible"] += 1
        for name in counts["matches"]:
            if replay[name][index][i] == candidate[output][j]:
                counts["matches"][name] += 1
                if name == counts["candidate_replay"]:
                    counts["same_shape_matches"] += 1


def diagnose(trace, n):
    """Summarize one cell. Within-path combinations reuse runs and are not independent samples."""
    paired, rows = _contrast(dict(enumerate(trace)), n)
    repeats = list(combinations(range(len(trace)), 2))
    native, left = _contrast({(i, j): (trace[i][0], trace[j][0]) for i, j in repeats}, n)
    candidate, right = _contrast({(i, j): (trace[i][1], trace[j][1]) for i, j in repeats}, n)
    # Non-paired runs can have the same injection position even when the assigned pair did not.
    # Reuse the full stream alignment checks. Never add these comparisons to admission counts.
    cross, _ = _contrast({(i, j): (a[0], b[1]) for i, a in enumerate(trace) for j, b in enumerate(trace) if i != j}, n)
    # Only the unpadded projection and the first block of a segmented MLP have matching replay heights.
    label = trace[0][1]["summary"]["g4_candidate"]
    replay = dict(
        o_out=_replay_counts(("local_o",), "local_o" if label in ("S", "M") else None),
        mlp_out=_replay_counts(("S", "local_mlp", "decode_mlp"), "S" if label in ("S", "OS") else None),
    )
    for stream, matches in enumerate(rows):
        for k, diff in matches.items():
            if diff["first"]:
                _check_replay(replay, trace[k], stream, diff["first"])
    return dict(
        paired=paired,
        native_repeat=native,
        candidate_repeat=candidate,
        other_pair_controls=cross,
        repeat_pairs_independent=False,
        aligned_by_stream=[len(r) for r in rows],
        changed_by_stream=[sum(d["changed"] for d in r.values()) for r in rows],
        first_stage_by_stream=[Counter(d["stage"] for d in r.values() if d["stage"]) for r in rows],
        missing_streams=paired["missing_streams"],
        repeatable_differences=[s for s, r in enumerate(rows) if _repeatable(r, left[s], right[s])],
        replay=replay,
    )
