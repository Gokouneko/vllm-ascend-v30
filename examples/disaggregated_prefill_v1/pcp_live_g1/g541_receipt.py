# SPDX-License-Identifier: Apache-2.0
"""Audit the simultaneous one-token decode window without importing torch or vLLM."""

from g1_verify import digest, require
from g541_plan import HIGH_LOADS, MAX_SEQS, OUTPUT, PROMPT, decoder_limits, prompt

DISCARD = 8
SAMPLES = 65
STEPS = DISCARD + SAMPLES


def prompt_hashes(trial):
    return [digest(prompt(trial["seed"], i)) for i in range(trial["load"])]


def validate_receipt(receipt, spec, trial):
    """Map the 65 measured worker calls to each stream's zero-based output token indices."""
    graph = spec["mode"] == "graph"
    load = trial["load"]
    limits = decoder_limits(spec["loads"])
    if limits.max_seqs > MAX_SEQS:
        mem = receipt.get("npu_memory", {})
        require(
            receipt.get("max_num_seqs") == limits.max_seqs
            and receipt.get("budget") == limits.budget
            and spec["kv_blocks"] == limits.kv_blocks
            and isinstance(mem, dict)
            and all(type(mem.get(k)) is int for k in ("free_bytes", "total_bytes", "peak_allocated_bytes"))
            and 0 <= mem["free_bytes"] <= mem["total_bytes"]
            and 0 < mem["peak_allocated_bytes"] <= mem["total_bytes"],
            "Unexpected G5.41 high-load decoder resources",
        )
    require(
        spec["mode"] in ("graph", "eager")
        and type(load) is int
        and 1 <= load <= HIGH_LOADS[-1]
        and load in spec["loads"]
        and receipt["trial"] == trial
        and receipt["mode"] == spec["mode"]
        and receipt["device"] == spec["d_device"]
        and receipt["kv_blocks"] == spec["kv_blocks"]
        and receipt["hccl_mb"] == spec["hccl_mb"]
        and receipt["captured"] == (spec["loads"] if graph else []),
        "Wrong G5.41 worker, trial or graph captures",
    )
    ids = receipt["ids"]
    require(
        isinstance(ids, list)
        and len(ids) == load
        and all(isinstance(r, str) and r for r in ids)
        and len(set(ids)) == load
        and receipt["prompts"] == prompt_hashes(trial),
        "G5.41 request or prompt mismatch",
    )
    times, positions, replays = (receipt[k] for k in ("times_ns", "positions", "replays"))
    require(
        all(isinstance(items, list) and len(items) == STEPS for items in (times, positions, replays))
        and all(type(t) is int and t > 0 for t in times)
        and all(t < u for t, u in zip(times, times[1:]))
        and all(hit is graph for hit in replays),
        "Invalid G5.41 window or replay evidence",
    )
    # After 256 prompt tokens, slot 256 consumes generated token 0 and produces token 1.
    for step, row in enumerate(positions):
        require(
            isinstance(row, list)
            and len(row) == load
            and all(
                type(p) is int and PROMPT <= p <= PROMPT + OUTPUT - 2 and p == start + step
                for p, start in zip(row, positions[0])
            ),
            "G5.41 expected consecutive cached positions for each decode stream",
        )
    return dict(
        ids=ids,
        offsets=[p - PROMPT + 1 for p in positions[DISCARD]],
        times_ns=times[DISCARD:],
        replays=sum(replays[DISCARD:]),
    )
