# SPDX-License-Identifier: Apache-2.0
"""Verify one admission, consecutive decoder batches and one full reuse for G5.26 and G5.27."""

from __future__ import annotations

from collections import Counter
from statistics import mean

import g5_verify
import g512_verify
import g514_verify
import g516_verify
import review_g3
from g1_verify import require
from g2_metrics import _stream
from g2_verify import _read
from g5_plan import resolve, topology, trial_dir
from g51_verify import _residency
from g55_verify import _operator_receipts
from g510_verify import _links
from g526_plan import SUFFIX, deployments, step_folders, threshold
from g535_model import profile


def _continuation(worker, prior, trial):
    # Slots may be permuted by the runner. The sampled token at each length must
    # reappear as the next input, and every original peer advances by one.
    n = trial["background"]
    require(
        worker["request"] == prior["request"]
        and worker["reuse_request"] == prior["reuse_request"]
        and worker["vocab_size"] == prior["vocab_size"]
        and set(worker["peers"]) == set(prior["peers"])
        and Counter(zip(worker["decode_lengths"], worker["decode_ids"]))
        == Counter(zip((x + 1 for x in prior["decode_lengths"]), prior["top1"][:n]))
        and worker["g516"]["worker_entry_ns"] >= prior["g516"]["logits_ready_ns"],
        "Append request, mixed clock or background trajectory changed between chunks",
    )
    trace = worker["g512"]
    earlier = prior["g512"]
    require(
        set(trace)
        == {
            "prefix_phase",
            "check",
            "retained_tensors",
            "checked_tensors",
            "check_start_ns",
            "release_start_ns",
            "check_end_ns",
        }
        | ({"reference_storage"} if "reference_storage" in earlier else set())
        and trace.get("reference_storage") == earlier.get("reference_storage")
        and all(trace[k] == earlier[k] for k in ("prefix_phase", "check", "retained_tensors", "checked_tensors"))
        and all(type(trace[k]) is int for k in ("check_start_ns", "release_start_ns", "check_end_ns"))
        and earlier["check_end_ns"] <= trace["check_start_ns"] <= trace["release_start_ns"] <= trace["check_end_ns"]
        and (not trace["checked_tensors"] or trace["check_start_ns"] < trace["release_start_ns"]),
        "Repeated prefix transfer or invalid continuation readback",
    )


def _prefix(folder, trial, turns, worker, route, setup_ms):
    timing = g512_verify._timing(trial, worker, turns)
    info = worker["g512"].get("transport")
    if route.width > 1:
        g514_verify._transport(info, trial, True)
        for device in route.order[1:]:
            g514_verify._transport(_read(folder / f"warm-{device}.json").get("transport"), trial, False)
    else:
        require(info is None, "Unexpected native transfer")
    cost = timing["warm_ms"] - setup_ms - sum(timing[k] for k in g512_verify.PREFIX)
    collective = (info or {}).get("collective_ms", 0)
    require(
        cost >= -1e-6
        and (info or {}).get("peer_wait_ms", 0) <= cost + 1e-5
        and collective <= timing["prefix_broadcast_ms"] + 1e-5,
        "Invalid prefix transfer timing",
    )
    return dict(
        warm_ms=timing["warm_ms"],
        deferred_prefix_ms=timing["warm_ms"] if trial["prefix_phase"] == "append" else 0.0,
        prefix_collective_ms=collective,
        **{k: timing[k] for k in g512_verify.PREFIX},
    )


def _positions(workers, turns, steps):
    # Every viable decode alignment must extend over all the continuation steps.
    choices = [review_g3._mixed(turns, worker) for worker in workers]
    starts = []
    for i in range(len(turns["bg"])):
        candidates = set.intersection(*({p - j for p in rows[i]["mixed_positions"]} for j, rows in enumerate(choices)))
        require(candidates, "No consecutive decode positions for a background stream")
        starts.append(sorted(candidates))
    gaps = []
    for row, candidates in zip(turns["bg"], starts):
        info, intervals = _stream(row)
        if len(candidates) != 1 or info["merged_chunks"]:
            continue
        start = candidates[0] - 1
        require(start >= 0 and start + len(steps) <= len(intervals), "Invalid gap index")
        gaps.append([(b - a) / 1e6 for a, b in intervals[start : start + len(steps)]])
    for j, step in enumerate(steps):
        values = [v[j] for v in gaps]
        step["mean_gap_ms"] = mean(values) if len(values) == len(starts) else None
        step["max_gap_ms"] = max(values) if len(values) == len(starts) else None
    return starts, len(gaps)


def inspect_trial(root, spec, trial, residents, active):
    count = trial["chunks"]
    require(
        type(count) is int
        and (count in (1, 2, 4) if spec.get("g539_chunked") else count in deployments(spec).values())
        and count == spec["chunks"]
        and trial["suffix"] == SUFFIX
        and trial["background"] in ((4, 16) if spec.get("g539_chunked") else (16,))
        and spec["long_prefill_token_threshold"] == threshold(count),
        "Unexpected decoder schedule",
    )
    folder = trial_dir(root, trial)
    paths = step_folders(folder, trial)
    require(
        set(folder.glob("chunk-*")) == (set(paths) if count > 1 else set())
        and (
            count == 1
            or not any(folder.glob("helper-*.json"))
            and not (folder / "worker.json").exists()
            and not (folder / "entry.json").exists()
        ),
        "Missing or unexpected step receipts",
    )
    spec, rows, turns = g5_verify.read_client(folder, spec, trial)
    pool = topology(spec)
    size = SUFFIX // count
    part = dict(trial, suffix=size)
    route = resolve(pool, part, size)
    workers, steps = [], []
    for j, path in enumerate(paths):
        record = g5_verify.check_step(folder, spec, trial, rows, turns, step_folder=path, index=j, steps=count)
        worker = _read(path / "worker.json")
        _operator_receipts(root, spec, part, pool, folder=path)
        _residency(path, route, residents)
        peers = [_read(path / f"helper-{d}.json") for d in route.order[1:]]
        lifecycle = [r.get("g510") for r in (worker, *peers)]
        if count > 1:
            fields = dict(chunks=count, chunk_index=j, chunk_size=size, chunk_prefix=8192 + j * size)
            entry = _read(path / "entry.json")
            require(
                all(all(r.get(k) == value for k, value in fields.items()) for r in (worker, entry, *peers))
                and all(entry[k] == worker[k] for k in ("peers", "decode_lengths", "decode_ids"))
                and (j == count - 1 or worker["teardown_ms"] == 0)
                and not (path / "warm.json").exists()
                and not any(path.glob("warm-*.json")),
                "Wrong chunk identity, premature teardown or repeated warm-up",
            )
        g516_verify.ttft_phases(worker, turns)
        require(worker["mixed_ms"] >= worker["exchange_ms"], "Exchange outside mixed forward")
        if j == 0:
            first_lifecycle = lifecycle
            links = _links(path, trial, route, worker, active)
            prefix = _prefix(folder, trial, turns, worker, route, links[0]["setup_ms"] if links else 0)
        else:
            require(lifecycle == first_lifecycle, "Changed link during one append")
            _continuation(worker, workers[-1], trial)
        workers.append(worker)
        steps.append(
            dict(
                index=j,
                prefix=8192 + j * size,
                tokens=size,
                shard=route.shard,
                owner_rows=record["owner_rows"],
                helper_rows=record["helper_rows"],
                mixed_ms=worker["mixed_ms"],
                exchange_ms=worker["exchange_ms"],
                kv_exchange_ms=worker.get("g515", {}).get("kv_exchange_ms", 0),
                kv_calls=worker.get("g515", {}).get("kv_calls", 0),
                checked_tensors=worker["g512"]["checked_tensors"],
            )
        )
    require(workers[-1]["g512"]["check_end_ns"] <= turns["reuse"]["first_ns"], "Late readback")
    starts, aligned = _positions(workers, turns, steps)
    record.update(
        chunks=count, tokens=SUFFIX, step_tokens=size, checked_tensors=sum(s["checked_tensors"] for s in steps)
    )
    require(
        record["checked_tensors"] == (count * 2 * profile(spec).layers if trial["prefix_audit"] else 0),
        "Incomplete per-step KV coverage",
    )
    return (
        record,
        turns,
        dict(
            steps=steps,
            starts=starts,
            aligned=aligned,
            prefix=prefix,
            links=links,
            transport=workers[0]["g512"].get("transport"),
        ),
    )


def verify_trial(root, spec, trial):
    """Check the complete append as soon as the owner and the wake requests return."""
    route = resolve(topology(spec), trial, trial["suffix"])
    # Trial 1 is the first four-rank warm-up. Full replay also reconstructs the lifetime across trials.
    active = {route.members: 1} if route.width > 1 and trial["index"] > 1 else {}
    record, turns, _ = inspect_trial(root, spec, trial, {}, active)
    return record, turns
