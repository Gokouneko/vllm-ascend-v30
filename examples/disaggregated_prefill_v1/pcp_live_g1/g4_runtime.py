# SPDX-License-Identifier: Apache-2.0
"""Bind the frozen profile to this run, and agree on an AUTO append before issuing its first collective."""

from __future__ import annotations

import json
import time

from g1_verify import require
from g2_bootstrap import engine
from g2_transport import wire

policy = engine("admission")


def read_profile(root, plan, signature):
    record = json.loads((root / "profile.json").read_text())
    require(
        record["nonce"] == plan["nonce"] and record["prefix_sha256"] == signature and record["model"] == plan["model"],
        "Stale G4 calibration",
    )
    if plan.get("g4r"):
        from g4_plan import RECHECK

        expected = {f"8192/{s}/{n}": label for (s, n), label in RECHECK.items()}
        require({k: v["candidate"] for k, v in record["table"].items()} == expected, "G4R candidates changed")
    return record["table"]


def select(worker, output, request, peers, layout):
    # Called after verifying a complete append and exactly one decode per peer.
    if not hasattr(worker, "_g4_table"):
        worker._g4_table = read_profile(worker._g2_root, worker._suite, worker._signature)
    return policy.decide(
        worker._g4_table,
        prefix=request.num_computed_tokens,
        suffix=output.num_scheduled_tokens[request.req_id],
        decodes=len(peers),
        block=layout.block,
        ready=worker._g2_channel is not None,
    )


def ticket(entry):
    result = {k: entry[k] for k in ("trial_index", "request", "prefix_sha256", "decision")}
    if "g4_candidate" in entry:
        result["g4_candidate"] = entry["g4_candidate"]
    return result


def extend(channel, cfg):
    # No future AUTO collectives are reserved. Both ranks append the same complete per-request protocol.
    require(channel.calls == len(channel.wire), "Incomplete previous PCP exchange")
    channel.wire.extend(wire(cfg)[cfg.layers + 1 :])


def confirm(folder, record, channel, cfg):
    start = time.monotonic_ns()
    path = folder / "accepted.json"
    while not path.is_file():
        if time.monotonic_ns() - start > 30_000_000_000:
            raise TimeoutError("No matching AUTO admission from H")
        time.sleep(0.0005)
    require(json.loads(path.read_text()) == ticket(record), "Unexpected H admission")
    extend(channel, cfg)
    record["admission_wait_ms"] = (time.monotonic_ns() - start) / 1e6


def check_entry(entry, trial, table, cfg):
    """H validates the observed prefix, shape, mode and independent decision before accepting a split."""
    decision = policy.decide(
        table,
        prefix=cfg.prefix,
        suffix=2 * cfg.half,
        decodes=len(entry["peers"]),
        block=cfg.block,
        ready=True,
    )
    require(
        entry["decision"] == decision
        and entry["mode"] == decision["mode"]
        and entry["trial_index"] == trial["index"]
        and trial["phase"] == "validation",
        "AUTO decision differs between D and H",
    )
    return decision["mode"] == "C"
