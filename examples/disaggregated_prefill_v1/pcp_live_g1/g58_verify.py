# SPDX-License-Identifier: Apache-2.0
"""Compare live, unpadded PCP against the same operators unsplit and against the original mixed step."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import g53_verify
import g55_verify
import review_g55
from g1_verify import require
from g2_verify import _read
from g5_plan import topology, trials
from g58_plan import CASES, MASKS

CANDIDATES = ("triton", "n6144")


def _case(root, spec, pool, group, residents):
    first = group[0]
    suffix, owner, stream = first["suffix"], first["owner"], first["stream"]
    by_arm = {trial["arm"]: trial for trial in group}
    data, probes, comparisons = {}, {}, {}
    store = root / "g53-values"
    for arm, trial in by_arm.items():
        row = data[arm] = g53_verify._capture(root, spec, trial, residents)
        probes[arm] = g55_verify._receipts(root, spec, trial, pool)
        # Even ambiguously assigned background rows must have valid files and greedy winners.
        for slot in range(spec["background"]):
            g53_verify._logits(store, row, row, slot, slot)

    def compare(a, b):
        result = g55_verify._comparison(
            root, by_arm[b], data[a], data[b], probes[a], probes[b], pool.rules[suffix], spec["background"]
        )
        pair = review_g55._pair(store, result, data[a], data[b], stream)
        pair["kv"] = {key: value for key, value in result["numeric"].items() if key != "reuse_logits"}
        # A different slot alone does not imply drift. Only count identifiable streams at the same position.
        pair["exact"] = pair["exact"] and not pair["changed_comparable_decode_logits"]
        comparisons[f"{a}_vs_{b}"] = pair
        return pair["exact"]

    controls = compare("native", "native_repeat")
    compare("native", "split")
    candidates = {}
    for name in CANDIDATES:
        full, repeat = f"native_{name}", f"{name}_repeat"
        split_exact = compare(full, name)
        repeat_exact = compare(name, repeat)
        # Evaluate every arm even when one comparison failed. Aligned streams can differ by pair.
        compatible = [compare("native", other) for other in (full, name, repeat)]
        candidates[name] = dict(
            split_exact=split_exact,
            repeat_exact=repeat_exact,
            consistent=split_exact and repeat_exact,
            compatible=all(compatible),
        )
    # Check the two gate paths directly. Similar distances to the old baseline do not imply equality.
    cross = [
        compare("native_triton", "native_n6144"),
        compare("triton", "n6144"),
        compare("triton_repeat", "n6144_repeat"),
    ]
    return dict(
        source=first["source"],
        owner=owner,
        suffix=suffix,
        stream=stream,
        seed=first["seed"],
        shard_order=list(pool.route(owner, suffix).order),
        controls_exact=controls,
        candidates=candidates,
        same_gate_results=all(cross),
        consistent=controls and all(cross) and all(row["consistent"] for row in candidates.values()),
        compatible=all(row["compatible"] for row in candidates.values()),
        comparisons=comparisons,
    )


def verify(root):
    spec = _read(root / "plan.json")
    require(spec.get("g58") is True, "Expected a G5.8 archive")
    sequence, pool = trials(spec), topology(spec)
    residents = {}
    cases = [
        _case(root, spec, pool, sequence[i * len(MASKS) : (i + 1) * len(MASKS)], residents) for i in range(len(CASES))
    ]
    require(len({pid for pid, _ in residents.values()}) == len(residents), "Duplicate G5.8 worker PID")
    status = "G58_REVIEW"
    if all(case["consistent"] for case in cases):
        status = "G58_PASS" if all(case["compatible"] for case in cases) else "G58_CANDIDATE"
    return dict(
        status=status,
        linear_backend=spec["linear_backend"],
        devices=spec["devices"],
        trials=len(sequence),
        pcp_trials=sum(t["mode"] == "C" for t in sequence),
        cases=cases,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    report = verify(parser.parse_args().root)
    print(json.dumps(report, indent=2, allow_nan=False))
    raise SystemExit(0 if report["status"] == "G58_PASS" else 1)
