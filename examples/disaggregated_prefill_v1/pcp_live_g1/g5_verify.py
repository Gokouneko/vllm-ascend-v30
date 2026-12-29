# SPDX-License-Identifier: Apache-2.0
"""Reconstruct each fixed group from the plan and audit on-disk G5 evidence without vLLM."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from g1_verify import digest, require
from g2_audit import compare_rows, validate_rows
from g2_verify import (
    LOCAL,
    _background,
    _check_shadow,
    _counts,
    _device,
    _identity,
    _read,
    _traffic,
)
from g5_plan import WAKE_MATCH, details, resolve, topology, trial_dir, trials, wake_id, wake_prompt
from g5_sweeps import WIDTH_STAGES, chunk_stage, fixed_width, phase_sweep
from g22_plan import cache_salt
from g535_model import DENSE, profile

LAYER_STAGES = ("g515", "g516", "g517", "g518", "g520", *WIDTH_STAGES)
TRANSPORT_STAGES = ("g514", *LAYER_STAGES)
PREFIX_STAGES = ("g513", *TRANSPORT_STAGES)


def _check_layer(spec, trial, width, worker, *rows):
    from g515_verify import check_exchange, check_settings

    check_settings(
        trial,
        *rows,
        repeated=spec.get("g516"),
        collective=spec.get("g517"),
        projections=spec.get("g518"),
        stock=spec.get("g520"),
        widths=fixed_width(spec),
    )
    check_exchange(worker, trial, width)


def _hot(route, rank, model=DENSE):
    """Count logical source buffers, independent of broadcast fan-out or collective grouping."""
    if route.width == 1:
        return LOCAL
    ids, hidden = 8 * route.tokens, 2 * model.hidden
    kv = route.shard * model.kv_bytes_per_token
    sent = kv + (ids if rank == 0 else hidden if rank == route.width - 1 else 0)
    return 2 + route.width * model.layers, sent, route.width * kv + ids + hidden - sent


def check_wake(spec, trial, device, join, wake):
    if "wake_match" in spec:
        expected = digest(wake_prompt(wake_id(spec, trial, device)))
        require(
            spec["wake_match"] == WAKE_MATCH
            and wake.get("prompt_sha256") == join.get("wake_prompt_sha256") == expected,
            f"D{device} wake prompt mismatch",
        )
    else:
        # Retain offline support for the first G5 archives, without silently downgrading a new run.
        require("prompt_sha256" not in wake and "wake_prompt_sha256" not in join, "Missing G5 wake protocol")
    require(
        wake["request_id"] == wake_id(spec, trial, device)
        and isinstance(wake["response_id"], str)
        and wake["response_id"].strip()
        and wake["n_tokens"] == 8
        and wake["final_route"] == "pd"
        and _identity(join["local_request"], wake),
        f"D{device} wake request mismatch",
    )


def _helpers(folder, spec, trial, route, warm, worker, *, step_folder=None):
    model = profile(spec)
    devices = route.order[1:]
    step_folder = step_folder or folder
    group = details(resolve(topology(spec), trial, trial["suffix"])) if step_folder != folder else worker["route"]
    for name in ("join", "warm", "helper", "wake"):
        parent = step_folder if name == "helper" else folder
        require(
            set(parent.glob(f"{name}-*.json")) == {parent / f"{name}-{d}.json" for d in devices},
            f"Missing or unexpected G5 {name} participant",
        )
    require((folder / "open.json").is_file() == bool(devices), "Wrong group opening")
    if devices:
        opened = _read(folder / "open.json")
        require(opened["request"] == warm["request"] and opened["route"] == group, "Wrong open request")
    pids = {worker["pid"]}
    for rank, device in enumerate(devices, 1):
        join = _read(folder / f"join-{device}.json")
        wake = _read(folder / f"wake-{device}.json")
        prefix = _read(folder / f"warm-{device}.json")
        helper = _read(step_folder / f"helper-{device}.json")
        if phase_sweep(spec):
            require(
                all(r.get("prefix_phase") == trial["prefix_phase"] for r in (join, opened, prefix, helper)),
                f"Inconsistent D{device} prefix phase",
            )
        if any(spec.get(stage) for stage in PREFIX_STAGES):
            require(
                all(r.get("prefix_audit") is trial["prefix_audit"] for r in (join, opened, prefix, helper)),
                f"Inconsistent D{device} prefix audit mode",
            )
        if any(spec.get(stage) for stage in TRANSPORT_STAGES):
            require(
                all(r.get("prefix_method") == trial["prefix_method"] for r in (join, opened, prefix, helper)),
                f"Inconsistent D{device} prefix method",
            )
        if any(spec.get(stage) for stage in LAYER_STAGES):
            _check_layer(spec, trial, route.width, helper, join, opened, prefix, helper)
            if trial["hot_method"] == "gather" and trial["prefix_audit"]:
                require(
                    helper["g515"]["gathered_sha256"] == worker["g515"]["gathered_sha256"],
                    f"G5.17 gathered KV disagrees on D{device}",
                )
        _device(join, helper, str(spec["model"]), device)
        _traffic(helper, _hot(route, rank, model))
        _counts(helper, route.shard, layers=model.layers)
        check_wake(spec, trial, device, join, wake)
        require(
            helper["pid"] not in pids
            and join["route"] == group
            and helper["route"] == worker["route"]
            and helper["rank"] == rank
            and helper["request"] == worker["request"]
            and prefix["request"] == warm["request"]
            and prefix["prefix_sha256"] == helper["prefix_sha256"] == warm["prefix_sha256"]
            and helper["shard_sha256"] == worker["shard_hashes"][rank],
            f"D{device} helper identity, prefix or shard mismatch",
        )
        pids.add(helper["pid"])


def verify_trial(root, spec, trial):
    """Validate owner and participant evidence against the selected route and the submitted requests."""
    if chunk_stage(spec):
        from g526_evidence import verify_trial as verify_chunks

        return verify_chunks(root, spec, trial)
    folder = trial_dir(root, trial)
    spec, rows, turns = read_client(folder, spec, trial)
    return check_step(folder, spec, trial, rows, turns), turns


def read_client(folder, spec, trial):
    """Check the single client append and its corresponding scheduler admission."""
    require(not (folder / "skipped.json").exists() and not any(folder.glob("failed-*.json")), "Aborted G5 trial")
    rows = [json.loads(line) for line in (folder / "requests.jsonl").read_text().splitlines() if line.strip()]
    salt = cache_salt(spec["nonce"], trial["index"])
    require(all(r["cache_salt"] == salt for r in rows), "Wrong trial cache salt")
    if spec.get("g520"):
        spec = dict(spec, background=trial["background"])
    widths = fixed_width(spec)
    if widths:
        require(spec["background"] == trial["background"], "Fixed decode load changed")
    mode, suffix = trial["mode"], trial["suffix"]
    if widths or spec.get("g520") or any(spec.get(f"g5{i}") for i in range(3, 19)):
        spec = dict(spec, seed=trial["seed"], pad_projections=trial["pad_projections"])
    elif spec.get("g52"):
        from g52_plan import seed_for

        spec = dict(spec, seed=seed_for(spec, trial))
    turns = validate_rows(rows, spec, mode, suffix=suffix)
    _check_shadow(
        _read(folder / "shadow.json"), turns, suffix=suffix, steps=trial["chunks"] if chunk_stage(spec) else 1
    )
    return spec, rows, turns


def check_step(folder, spec, trial, rows, turns, *, step_folder=None, index=0, steps=1, branch=None):
    """Validate per-rank evidence for this part of the admitted request."""
    require(
        type(spec.get("g535_moe", False)) is bool and spec.get("g535_moe", False) is trial.get("g535_moe", False),
        "Inconsistent G5 model selection",
    )
    model = profile(spec)
    low_memory = spec.get("g536_low_memory", False)
    require(
        type(low_memory) is bool
        and low_memory is trial.get("g536_low_memory", False)
        and (not low_memory or (spec.get("g536_graph") is True and spec.get("g535_moe") is True)),
        "Inconsistent G5.36 low-memory selection",
    )
    step_folder = step_folder or folder
    if branch is not None:
        require(
            spec.get("g537_frequency") is True
            and 0 <= branch < trial["injections"]
            and step_folder == folder / f"event-{branch:02d}"
            and index == 0
            and steps == 1,
            "Invalid G5.37 event folder",
        )
    reuse = branch is None or branch + 1 == trial["injections"]
    mode, suffix, n = trial["mode"], trial["suffix"], spec["background"]
    size = suffix // steps
    warm = _read(folder / "warm.json")
    worker = _read(step_folder / "worker.json")
    armed = _read((step_folder if branch is not None else folder) / "armed.json")
    entry = _read(step_folder / "entry.json")
    route = resolve(topology(spec), dict(trial, suffix=size), worker["scheduled"] - n)
    _device(warm, worker, str(spec["model"]), route.owner)
    _traffic(worker, _hot(route, 0, model), "mixed_ms", "teardown_ms")
    _counts(worker, n + route.shard, layers=model.layers)
    _background(worker, turns, final=index + 1 == steps)
    append = turns["append"]
    split = route.width > 1
    require(
        armed["port"] == trial["port"]
        and armed["model"] == str(spec["model"])
        and armed["background"] == n
        and armed.get("suffix", 4096) == suffix
        and armed["mode"] == worker["mode"] == mode
        and _identity(warm["request"], turns["prime"])
        and _identity(worker["request"], append)
        and (_identity(worker["reuse_request"], turns["reuse"]) if reuse else "reuse_request" not in worker)
        and armed["prompt_sha256"] == worker["prompt_sha256"] == append["prompt_sha256"],
        "Mismatched G5 requests or session",
    )
    prefix = warm["prefix_sha256"]
    diagnostic = True
    if phase_sweep(spec):
        require(
            warm.get("prefix_phase") == worker.get("g512", {}).get("prefix_phase") == trial["prefix_phase"]
            and all(
                entry.get("g512", {}).get(key) == worker["g512"].get(key)
                for key in ("prefix_phase", "warm_start_ns", "warm_end_ns")
            ),
            "Inconsistent G5.24 owner prefix phase or timestamps",
        )
    if any(spec.get(stage) for stage in TRANSPORT_STAGES):
        require(warm.get("prefix_method") == trial["prefix_method"], "Unexpected G5.14 owner prefix method")
    if any(spec.get(stage) for stage in PREFIX_STAGES):
        diagnostic = trial["check"] in ("batched", "drain")
        require(
            trial["prefix_audit"] is diagnostic and warm.get("prefix_audit") is diagnostic,
            "Unexpected prefix audit mode",
        )
    if diagnostic:
        require(isinstance(prefix, str) and len(prefix) == 64 and len(bytes.fromhex(prefix)) == 32, "Bad prefix digest")
    else:
        require(prefix is None, "Unexpected digest in a timing trial")
    start = 8192 + index * size
    ids = append["prompt_ids"][start : start + size]
    hashes = [digest(ids[i : i + route.shard]) for i in range(0, size, route.shard)]
    require(
        worker["route"] == details(route)
        and worker["width"] == route.width
        and worker["shard"] == route.shard
        and worker["shard_hashes"] == hashes
        and worker["pad_projections"] is (split and spec["pad_projections"])
        and all(
            entry[k] == worker[k]
            for k in ("mode", "request", "route", "shard_hashes", "prompt_sha256", "pad_projections")
        ),
        "G5 route, projection padding or shard mismatch",
    )
    skip_readback = (
        any(spec.get(stage) is True for stage in ("g512", *PREFIX_STAGES))
        and trial.get("check") == "no_readback"
        and trial.get("variant") == "resident"
    )
    if skip_readback:
        trace = worker.get("g512", {})
        require(
            split
            and trace.get("check") == "no_readback"
            and trace.get("checked_tensors") == 0
            and trace.get("retained_tensors") == (0 if low_memory else 2 * model.layers)
            and trace.get("reference_storage") == ("none" if low_memory else None),
            "Expected explicit G5.12 no-readback evidence",
        )
    require(
        (worker["reuse_hit"] == 8192 + suffix if reuse else "reuse_hit" not in worker)
        and worker["committed"] is True
        and worker["warm_pages_match"] is True
        and worker["kv_checked"] is (split and not skip_readback),
        "Missing G5 commit, warm residency or reuse evidence",
    )
    require(
        type(worker["vocab_size"]) is int
        and all(max(r["prompt_ids"] + r["output_ids"]) < worker["vocab_size"] for r in rows),
        "Token outside model vocabulary",
    )
    if any(spec.get(stage) for stage in LAYER_STAGES):
        _check_layer(spec, trial, route.width, worker, warm)
    _helpers(folder, spec, trial, route, warm, worker, step_folder=step_folder)
    record = dict(
        **details(route),
        index=trial["index"],
        mode=mode,
        pad_projections=worker["pad_projections"],
        owner_rows=n + route.shard,
        helper_rows=[route.shard] * (route.width - 1),
        hot_calls=worker["calls"],
        kv_checked=worker["kv_checked"],
        reuse_hit=worker.get("reuse_hit"),
        prefix_sha256=prefix,
        vocab_size=worker["vocab_size"],
    )
    return record


def verify(root):
    spec = _read(root / "plan.json")
    if chunk_stage(spec):
        raise ValueError("Use g526_verify.py on the parent of both deployments")
    if spec.get("g525"):
        from g525_verify import verify as verify_long

        return verify_long(root)
    if spec.get("g524"):
        from g524_verify import verify as verify_prefix_phase

        return verify_prefix_phase(root)
    if spec.get("g523"):
        from g523_verify import verify as verify_lengths

        return verify_lengths(root)
    if spec.get("g521"):
        from g521_verify import verify as verify_widths

        return verify_widths(root)
    if spec.get("g535_moe"):
        from g535_verify import verify as verify_moe

        return verify_moe(root)
    if spec.get("g534_control"):
        from g534_verify import verify as verify_control

        return verify_control(root)
    if spec.get("g532_confirm"):
        from g532_verify import verify as verify_confirmation

        return verify_confirmation(root)
    if spec.get("g531_trigger"):
        from g531_verify import verify as verify_trigger

        return verify_trigger(root)
    if spec.get("g520"):
        from g520_verify import verify as verify_loads

        return verify_loads(root)
    if spec.get("g518"):
        from g518_verify import verify as verify_projections

        return verify_projections(root)
    if spec.get("g517"):
        from g517_verify import verify as verify_collectives

        return verify_collectives(root)
    if spec.get("g516"):
        from g516_verify import verify as verify_repeats

        return verify_repeats(root)
    if spec.get("g515"):
        from g515_verify import verify as verify_exchange

        return verify_exchange(root)
    if spec.get("g514"):
        from g514_verify import verify as verify_packing

        return verify_packing(root)
    if spec.get("g513"):
        from g513_verify import verify as verify_prefix

        return verify_prefix(root)
    if spec.get("g512"):
        from g512_verify import verify as verify_control

        return verify_control(root)
    if spec.get("g511"):
        from g511_verify import verify as verify_readback

        return verify_readback(root)
    if spec.get("g510"):
        from g510_verify import verify as verify_resident_links

        return verify_resident_links(root)
    if spec.get("g59"):
        from g59_verify import verify as verify_retrieval

        return verify_retrieval(root)
    if spec.get("g58"):
        from g58_verify import verify as verify_gates

        return verify_gates(root)
    if spec.get("g57"):
        from g57_verify import verify as verify_precision

        return verify_precision(root)
    if spec.get("g56"):
        from g56_verify import verify as verify_replay

        return verify_replay(root)
    if spec.get("g55"):
        from g55_verify import verify as verify_operators

        return verify_operators(root)
    if spec.get("g54"):
        from g54_verify import verify as verify_projections

        return verify_projections(root)
    if spec.get("g53"):
        from g53_verify import verify as verify_accuracy

        return verify_accuracy(root)
    require(spec["experiment"] == "G5" and type(spec["pad_projections"]) is bool, "Invalid G5 plan")
    records, pairs = [], []
    status = "G5_PASS"
    for trial in trials(spec):
        record, turns = verify_trial(root, spec, trial)
        records.append(record)
        if trial["mode"] == "B1":
            baseline, native = record, turns
            continue
        # trials() puts the same owner's B1 immediately before each C.
        require(baseline["vocab_size"] == record["vocab_size"], "Different model vocabularies")
        result = compare_rows(native, turns)
        result["same_warm_prefix"] = baseline["prefix_sha256"] == record["prefix_sha256"]
        if result["mismatches"] or not result["same_warm_prefix"]:
            status = "G5_REVIEW"
        result["mismatches"] = [
            dict(turn=m["turn"], index=m["index"], field=m["field"], position=m["position"])
            for m in result["mismatches"]
        ]
        pairs.append(dict(owner=trial["owner"], suffix=trial["suffix"], width=record["width"], **result))
    fields = ("devices", "owners", "lengths", "rules", "background", "pad_projections")
    summary = dict(status=status, pcp_trials=len(pairs), trials=records, pairs=pairs, **{k: spec[k] for k in fields})
    if "wake_match" in spec:
        require(spec["wake_match"] == WAKE_MATCH, "Unknown G5 wake protocol")
        summary["wake_match"] = spec["wake_match"]
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    root = parser.parse_args().root
    plan = _read(root / "plan.json")
    if plan.get("g52"):
        from g52_verify import verify as verify_concurrent

        summary = verify_concurrent(root)
    elif plan.get("g51"):
        from g51_verify import verify as verify_four_owners

        summary = verify_four_owners(root)
    else:
        summary = verify(root)
    print(json.dumps(summary, indent=2))
    raise SystemExit(
        0
        if summary["status"]
        in (
            "G5_PASS",
            "G51_PASS",
            "G52_PASS",
            "G53_PASS",
            "G54_PASS",
            "G55_PASS",
            "G56_PASS",
            "G57_PASS",
            "G58_PASS",
            "G59_PASS",
            "G510_PASS",
            "G511_PASS",
            "G512_PASS",
            "G513_PASS",
            "G521_PASS",
            "G523_PASS",
            "G524_PASS",
            "G525_PASS",
        )
        else 1
    )
