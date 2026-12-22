# SPDX-License-Identifier: Apache-2.0
"""Audit the resident four-decoder G5.1 matrix and compare each role against the first D."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import g5_verify
from g1_verify import require
from g2_audit import compare_rows, validate_rows
from g5_plan import WAKE_MATCH, details, groups, resolve, topology, trial_dir, trials

RULES = "2048:2,3072:4,4096:4,6144:4"


def check_plan(spec):
    """G5.1 uses one fixed length table and visits every device in physical configuration order."""
    require(isinstance(spec, dict) and spec.get("experiment") == "G5" and spec.get("g51") is True, "Expected G5.1")
    devices = spec.get("devices")
    require(
        isinstance(devices, list)
        and len(devices) == 4
        and spec.get("owners") == devices
        and all(type(d) is int for d in spec["owners"])
        and spec.get("rules") == RULES
        and spec.get("lengths") == list(groups.parse_rules(RULES)),
        "G5.1 requires all four owners and the fixed length table",
    )
    require(
        spec.get("wake_match") == WAKE_MATCH
        and type(spec.get("seed")) is int
        and spec["seed"] > 0
        and type(spec.get("background")) is int
        and 1 <= spec["background"] <= 16
        and type(spec.get("pad_projections")) is bool,
        "Invalid G5.1 wake, seed, background or padding configuration",
    )
    topology(spec)  # Reject duplicate or invalid physical device IDs.


def _residency(folder, route, residents):
    for rank, device in enumerate(route.order):
        receipt = json.loads((folder / ("worker.json" if rank == 0 else f"helper-{device}.json")).read_text())
        # Group IDs are process-local. The same numeric group ID can occur on different devices.
        identity = receipt["pid"], receipt["group_id"]
        require(residents.setdefault(device, identity) == identity, f"D{device} changed process or default group")


def _compare(reference, turns, record):
    base, prefix = reference
    diff = compare_rows(base, turns)
    target, background = [], []
    for item in diff["mismatches"]:
        dest = background if item["turn"] == "bg" else target
        dest.append({key: item[key] for key in ("turn", "index", "field", "position")})
    return dict(
        owner=record["owner"],
        suffix=record["suffix"],
        mode=record["mode"],
        same_warm_prefix=prefix == record["prefix_sha256"],
        target_mismatches=target,
        background_mismatches=background,
    )


def verify(root):
    spec = json.loads((root / "plan.json").read_text())
    check_plan(spec)
    summary = g5_verify.verify(root)
    sequence = trials(spec)
    require(
        summary["status"] in ("G5_PASS", "G5_REVIEW")
        and len(sequence) == len(summary["trials"]) == 32
        and len(summary["pairs"]) == summary["pcp_trials"] == 16,
        "Incomplete G5.1 trial matrix",
    )
    pool = topology(spec)
    first = spec["devices"][0]
    residents, coverage, reference, cross = {}, {}, {}, []
    review = summary["status"] == "G5_REVIEW"
    for trial, record in zip(sequence, summary["trials"]):
        route = resolve(pool, trial, trial["suffix"])
        expected = dict(
            **details(route),
            index=trial["index"],
            mode=trial["mode"],
            owner_rows=spec["background"] + route.shard,
            helper_rows=[route.shard] * (route.width - 1),
        )
        require(all(record[k] == v for k, v in expected.items()), "Unexpected G5.1 owner, group or shard rows")
        if route.width > 1:
            row = coverage.setdefault(
                route.tokens,
                dict(
                    suffix=route.tokens,
                    width=route.width,
                    shard=route.shard,
                    owner_rows=record["owner_rows"],
                    helper_rows=record["helper_rows"],
                    owners=[],
                ),
            )
            row["owners"].append(route.owner)
        folder = trial_dir(root, trial)
        _residency(folder, route, residents)
        rows = [json.loads(line) for line in (folder / "requests.jsonl").read_text().splitlines() if line.strip()]
        turns = validate_rows(rows, spec, trial["mode"], suffix=route.tokens)
        key = route.tokens, trial["mode"]
        if route.owner == first:
            reference[key] = turns, record["prefix_sha256"]
        else:
            result = _compare(reference[key], turns, record)
            if result["target_mismatches"] or result["background_mismatches"] or not result["same_warm_prefix"]:
                review = True
            cross.append(result)
    require(len({pid for pid, _ in residents.values()}) == 4, "Expected four independent decoder processes")
    require(
        len(cross) == 24
        and list(coverage) == spec["lengths"]
        and all(row["owners"] == spec["devices"] for row in coverage.values()),
        "Missing G5.1 owner coverage",
    )
    summary.update(
        status="G51_REVIEW" if review else "G51_PASS",
        seed=spec["seed"],
        reference_owner=first,
        resident_decoders=len(residents),
        coverage=list(coverage.values()),
        cross_owner=cross,
    )
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    report = verify(parser.parse_args().root)
    print(json.dumps(report, indent=2))
    raise SystemExit(0 if report["status"] == "G51_PASS" else 1)
