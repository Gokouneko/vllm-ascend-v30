# SPDX-License-Identifier: Apache-2.0
"""Recheck G5.27 mixed gaps from same-host raw records without starting any service."""

from __future__ import annotations

import argparse
import hashlib
import json
from math import isclose
from pathlib import Path
from statistics import mean, median

import g5_verify
import g526_verify
import review_g3
from g1_verify import require
from g2_metrics import _stream
from g2_verify import _match, _read
from g5_plan import trial_dir
from g524_plan import METHODS
from g526_plan import step_folders


def _starts(turns, workers):
    """Keep only positions consistent with token pairs, clocks and per-step runner permutations."""
    streams = turns["bg"]
    choices = [review_g3._mixed(turns, w, include_slots=True) for w in workers]
    domains = []
    for i, row in enumerate(streams):
        starts = set.intersection(*({p - j for p in step[i]["mixed_positions"]} for j, step in enumerate(choices)))
        # A client may lag arbitrarily. The timestamp taken before sampling is a lower bound only.
        domains.append(
            {
                p
                for p in starts
                if p > 0 and all(row["chunks"][p + j][0] >= w["g516"]["logits_ready_ns"] for j, w in enumerate(workers))
            }
        )

    # Pruning a start at one step can strand a different stream at another step.
    # Keep a conservative superset if the whole trajectory is still ambiguous.
    changed = True
    while changed:
        changed = False
        for j, (worker, step) in enumerate(zip(workers, choices)):
            lengths = worker["decode_lengths"]
            offsets = [row["prompt_tokens"] + j for row in streams]
            edges = [
                [slot for slot in match["slots"] if lengths[slot] - offsets[i] in domains[i]]
                for i, match in enumerate(step)
            ]
            _match(edges, f"G5.28 clocks or tokens at step {j}")
            for i, slots in enumerate(edges):
                # Equal length and token pair imply interchangeable rows at this step.
                representatives = {lengths[slot] - offsets[i]: slot for slot in slots}
                if len(representatives) > 1:
                    for start, slot in representatives.items():
                        if not review_g3._possible(edges, i, slot):
                            domains[i].remove(start)
                            changed = True
    return domains


def _gap(turns, workers, arm):
    """Bound the mean cumulative excess over all streams without interpolating deliveries."""
    pre = arm["timing"]["bg_pre16_ms"]
    prior = arm["timing"]["mixed_gap_excess_ms"]
    if pre is None or any(_stream(row)[0]["merged_chunks"] for row in turns["bg"]):
        require(prior is None, "Original gap lacks token delivery evidence")
        return None
    domains = _starts(turns, workers)
    aligned = sum(len(d) == 1 for d in domains)
    require(aligned >= arm["aligned_streams"], "Lost a previously aligned stream")
    n = len(workers)
    gaps = []
    for row, starts in zip(turns["bg"], domains):
        times = row["chunks"]
        gaps.append([times[p + n - 1][0] - times[p - 1][0] for p in starts])
    # Extrema need not be mutually attainable. These are outer bounds, even for correlated streams.
    low, high = [mean(f(g) for g in gaps) / 1e6 - n * pre for f in (min, max)]
    if prior is not None:
        require(aligned == len(domains) and isclose(low, prior, abs_tol=1e-8), "Previously measured gap changed")
    return dict(
        before=arm["aligned_streams"],
        after=aligned,
        streams=len(domains),
        pre_ms=pre,
        low_ms=low,
        high_ms=high,
        old_exact=prior is not None,
    )


def _trial(root, spec, trial, arm):
    folder = trial_dir(root, trial)
    _, _, turns = g5_verify.read_client(folder, spec, trial)
    workers = [_read(d / "worker.json") for d in step_folders(folder, trial)]
    return _gap(turns, workers, arm)


def _delta(single, chunked):
    if single is None or chunked is None:
        return None
    # For two steps vs one, using a shared baseline b shifts the own-baseline delta by 2*C-S-b.
    return dict(
        old_exact=single["old_exact"] and chunked["old_exact"],
        exact=all(a["streams"] == a["after"] for a in (single, chunked)),
        low_ms=chunked["low_ms"] - single["high_ms"],
        high_ms=chunked["high_ms"] - single["low_ms"],
        baseline_delta_ms=chunked["pre_ms"] - single["pre_ms"],
    )


def _stats(groups):
    repeats = [r for group in groups for r in group if r is not None]
    usable = [group for group in groups if None not in group]
    exact = [group for group in usable if all(r["exact"] for r in group)]
    known = [r for r in repeats if r["exact"]]
    result = dict(
        groups=len(groups),
        old_exact_groups=sum(all(r["old_exact"] for r in g) for g in usable),
        exact_groups=len(exact),
        bounded_groups=len(usable),
        old_exact_pairs=sum(r["old_exact"] for r in repeats),
        exact_pairs=len(known),
        exact_pair_wins=sum(r["low_ms"] < 0 for r in known),
    )
    for key, factor in (("own", 0), ("common_mean", 1.5), ("common_single", 2)):

        def value(group, field, weight=factor):
            return mean(r[field] + weight * r["baseline_delta_ms"] for r in group)

        lows = [value(g, "low_ms") for g in usable]
        highs = [value(g, "high_ms") for g in usable]
        values = [value(g, "low_ms") for g in exact]
        result[key] = dict(
            exact_median_ms=median(values) if values else None,
            exact_mean_ms=mean(values) if values else None,
            exact_wins=sum(v < 0 for v in values),
            exact_wins_twice=sum(all(value([r], "low_ms") < 0 for r in g) for g in exact),
            median_bounds_ms=[median(lows), median(highs)] if usable else None,
            definite_wins=sum(v < 0 for v in highs),
            definite_losses=sum(v > 0 for v in lows),
        )
    return result


def review(root):
    original = (root / "summary.json").read_bytes()
    source = json.loads(original)
    require(source["status"] in ("G527_REVIEW", "G527_PASS", "G527_CANDIDATE"), "Expected a G5.27 result root")
    require("different_inputs" not in source["review_reasons"], "Cannot compare different inputs")
    rebuilt = g526_verify.verify(root)
    require(json.loads(json.dumps(rebuilt, allow_nan=False)) == source, "Raw evidence differs from summary.json")
    specs, jobs = g526_verify._plans(root)
    require(specs["chunked"]["chunks"] == 2, "Expected two chunks")
    names = ("single", "chunked")
    cases = [source["deployments"][name]["cases"] for name in names]
    results = {}
    for method in METHODS:
        rows = []
        for left, right in zip(*cases):
            owner, seed = left["owner"], left["seed"]
            require((owner, seed) == (right["owner"], right["seed"]), "Mismatched deployment pair")
            trials = []
            for repeat in (1, 2):
                slot = f"{method}{repeat}"
                data = {}
                for name, case in zip(names, (left, right)):
                    arm = case["arms"][slot]
                    trial = jobs[name][arm["index"]]
                    require(trial["slot"] == slot and not trial["warmup"], "Wrong timing arm")
                    data[name] = _trial(root / name, specs[name], trial, arm)
                trials.append(dict(**data, delta=_delta(**data)))
            rows.append(dict(owner=owner, seed=seed, repeats=trials))
        groups = [[r["delta"] for r in row["repeats"]] for row in rows]
        owners = sorted({row["owner"] for row in rows})
        overall = _stats(groups)
        require(
            overall["old_exact_groups"] == source["timing"][method]["mixed_gap_excess_ms"]["n"],
            "Original alignment count changed",
        )
        results[method] = dict(
            overall=overall,
            by_owner={str(o): _stats([g for g, row in zip(groups, rows) if row["owner"] == o]) for o in owners},
            cases=rows,
        )
    return dict(
        status="G528_RECHECKED",
        source_status=source["status"],
        source_sha256=hashlib.sha256(original).hexdigest(),
        deployment_order=source["deployment_order"],
        intervals=specs["single"]["bg_output"] - 1,
        delta="chunked_minus_single",
        methods=results,
    )


def _save(path, content):
    if path.exists():
        require(path.read_bytes() == content, f"Refusing to overwrite {path}")
    else:
        with path.open("xb") as stream:
            stream.write(content)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="Original G5.27 directory containing both deployments")
    parser.add_argument("--run", type=int, default=1, help="Output run number")
    args = parser.parse_args()
    require(args.run > 0, "Invalid run number")
    report = review(args.root)
    path = args.root / f"pcp-live-g528-run{args.run}-summary.json"
    content = (json.dumps(report, separators=(",", ":"), allow_nan=False) + "\n").encode()
    checksum = path.with_suffix(".json.sha256")
    _save(path, content)
    _save(checksum, f"{hashlib.sha256(content).hexdigest()}  {path.name}\n".encode())
    print(report["status"], report["source_status"])
    print("early", json.dumps(report["methods"]["early"]["overall"], indent=2))
    print(path)
    print(checksum)


if __name__ == "__main__":
    main()
