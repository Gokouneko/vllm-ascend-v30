# SPDX-License-Identifier: Apache-2.0
"""Keep the early KV preparation and helper standby, then run a local append."""

from __future__ import annotations

import time

from g1_verify import require
from g2_transport import counters
from g5_plan import details

PREFIX = dict(prefix_method="packed", prefix_audit=False)
HOT = dict(hot_method="gather", poll_ms=1, prepare_only=True)


def preparation_route(spec, trial, pool, local):
    """The borrowed group must never change the scheduled append or its physical rows."""
    route = pool.route(trial["owner"], trial["suffix"])
    require(
        spec.get("g534_control") is True
        and trial.get("prepare_only") is True
        and trial["slot"] in ("warm1", "warm2")
        and trial["mode"] == "B1"
        and trial["arm"] == trial["variant"] == trial["check"] == "native"
        and trial["prefix_audit"] is False
        and local.width == 1
        and local.owner == route.owner
        and local.tokens == route.tokens
        and route.width == 4,
        "G5.34 standby requires a four-card prefix and a local append",
    )
    return route


def check_prepared_link(trial, wire):
    """Only the explicit local-entry receipt can return a prefix-only link to the pool."""
    hot = wire.hot  # Rejects any incomplete prefix, including a missing helper acknowledgement.
    require(
        trial["variant"] == "resident"
        and trial["mode"] == "B1"
        and trial["slot"] in ("warm1", "warm2")
        and getattr(wire, "standby_request", None)
        and not hasattr(wire, "_chunk_end")
        and wire.prefix_stats["method"] == "packed"
        and wire.warm.calls == wire.prefix_stats["data_calls"] + 3
        and not any(counters(hot).values()),
        "Cannot reuse an incomplete or active G5.34 standby link",
    )


def receipt(wire, route, local, state, prime, entry):
    require(
        entry["route"] == details(local)
        and entry["mode"] == "B1"
        and entry["warm_pages_match"] is True
        and entry["request"]
        and not hasattr(wire, "standby_request"),
        "Expected one local G5.34 append with the original prefix pages",
    )
    wire.standby_request = entry["request"]
    return dict(
        **state,
        **PREFIX,
        **HOT,
        **counters(wire.hot),
        route=details(route),
        rank=wire.rank,
        request=entry["request"],
        prime_request=prime,
        prefix_sha256=None,
        warm_calls=wire.warm.calls,
        transport=wire.prefix_stats,
        g510=wire.lifecycle,
    )


def standby(worker, wire, state, prime, prefixes, wait_record, started):
    root = worker._g2_folder
    entry = wait_record(root, "entry", worker._spec["timeout"], poll_ms=HOT["poll_ms"])
    seen = time.monotonic_ns()
    # Hold the actual tensors until the owner has admitted and checked the native batch.
    require(len(prefixes) == worker._cfg.layers, "Missing G5.34 standby KV")
    record = receipt(wire, worker._prepare_route, worker._route, state, prime, entry)
    record.update(retained_layers=len(prefixes), wait_start_ns=started, entry_seen_ns=seen)
    return record
