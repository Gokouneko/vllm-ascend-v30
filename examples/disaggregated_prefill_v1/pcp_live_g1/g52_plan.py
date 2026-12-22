# SPDX-License-Identifier: Apache-2.0
"""Disjoint, single-host G5.2 waves. One request per group, one P for the whole deployment."""

from __future__ import annotations

import time

from g1_verify import require
from g5_plan import WAKE_MATCH, resolve, save, topology, trial_dir, trials

RULES = "2048:2,4096:4"


def seed_for(spec, trial):
    """Give each owner its own reproducible inputs, shared only by that owner's controls."""
    return spec["seed"] + spec["devices"].index(trial["owner"])


def waves(spec):
    """Pair concurrent B1 controls and C trials at each offset within the fixed groups."""
    devices = spec["devices"]
    require(
        spec.get("g52") is True
        and not spec.get("g51")
        and spec.get("experiment") == "G5"
        and spec.get("wake_match") == WAKE_MATCH
        and spec["pad_projections"] is False
        and len(devices) in (4, 8)
        and spec["owners"] == devices
        and spec["rules"] == RULES
        and spec["lengths"] == ([2048, 4096] if len(devices) == 8 else [2048])
        and type(spec["seed"]) is int
        and spec["seed"] > 0,
        "G5.2 needs 8 D (2048 and 4096) or 4 D (2048), all owners, the default rules and no padding",
    )
    pool = topology(spec)
    lookup = {(t["owner"], t["suffix"], t["mode"]): t for t in trials(spec)}
    result = []
    for suffix in spec["lengths"]:
        width = pool.rules[suffix]
        for offset in range(width):
            for mode in ("B1", "C"):
                result.append([lookup[group[offset], suffix, mode] for group in pool.groups(width)])
    return result


def selection(number, wave, pool):
    """Publish a single atomic map before any wake request or prime reaches a decoder."""
    by_device = {}
    for trial in wave:
        route = resolve(pool, trial, trial["suffix"])
        for device in route.members:
            key = str(device)
            require(key not in by_device, "A decoder cannot belong to two simultaneous appends")
            by_device[key] = trial["index"]
    return dict(wave=number, index=wave[0]["index"], by_device=by_device)


def rendezvous(root, number, wave, trial, timeout):
    """Wait only after each owner has admitted the mixed step. Keep this wait outside forward timing."""
    require(trial in wave, "Unexpected G5.2 barrier participant")
    folder = trial_dir(root, trial)
    ready = time.monotonic_ns()
    save(folder / "g52-ready.json", dict(wave=number, owner=trial["owner"], index=trial["index"], ready_ns=ready))
    pending = {trial_dir(root, other) for other in wave if other != trial}
    deadline = time.monotonic() + timeout
    while pending:
        pending = {peer for peer in pending if not (peer / "g52-ready.json").is_file()}
        if not pending:
            break
        if any((peer / "skipped.json").exists() or any(peer.glob("failed-*.json")) for peer in pending):
            raise RuntimeError(f"G5.2 wave {number} aborted before all appends were ready")
        if time.monotonic() >= deadline:
            raise TimeoutError(f"G5.2 wave {number} missing owners in {[peer.name for peer in pending]}")
        time.sleep(0.001)
    return ready
