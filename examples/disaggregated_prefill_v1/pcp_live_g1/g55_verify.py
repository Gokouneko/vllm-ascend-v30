# SPDX-License-Identifier: Apache-2.0
"""Separate original-result compatibility from split-vs-unsplit consistency of the new operators."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import g53_verify
import g54_probe
import g54_verify
from g1_verify import require
from g2_verify import _read
from g5_plan import resolve, topology, trial_dir, trials
from g55_plan import CASES, MASKS, MODULES
from g535_model import profile


def _operator_receipts(root, spec, trial, pool, *, folder=None):
    folder = folder or trial_dir(root, trial)
    route = resolve(pool, trial, trial["suffix"])
    background = trial["background"] if spec.get("g520") else spec["background"]
    selected = trial["operators"]
    counts = {key: profile(spec).layers if key in selected else 0 for key in MODULES}
    for rank, device in enumerate(route.order):
        record = _read(folder / (f"helper-{device}.json" if rank else "worker.json"))
        evidence = record.get("g55")
        require(
            isinstance(evidence, dict)
            and evidence.get("backend") == spec["linear_backend"]
            and evidence.get("operators") == selected
            and ("gate_impl" not in trial or evidence.get("gate_impl") == trial["gate_impl"])
            and evidence.get("rows") == route.shard + (0 if rank else background)
            and evidence.get("counts") == counts,
            f"Wrong G5.5 operator evidence on D{device}",
        )
        if (
            spec.get("g59")
            or spec.get("g510")
            or spec.get("g511")
            or spec.get("g512")
            or spec.get("g513")
            or spec.get("g514")
            or spec.get("g515")
            or spec.get("g516")
            or spec.get("g517")
            or spec.get("g518")
            or spec.get("g520")
            or spec.get("g521")
            or spec.get("g523")
            or spec.get("g524")
            or spec.get("g525")
            or spec.get("g526")
            or spec.get("g527")
        ):
            require(
                record.get("g59_arm") == trial["arm"] and not ({"g53_arm", "g53_mixed_logits", "g54"} & record.keys()),
                f"Unexpected G5.9 arm or probe on D{device}",
            )


def _receipts(root, spec, trial, pool):
    _operator_receipts(root, spec, trial, pool)
    return g54_verify._receipts(root, spec, trial, pool)


def _comparison(root, trial, left, right, reference, candidate, width, n):
    result = g53_verify._comparison(root / "g53-values", trial, left, right)
    result["operators"] = trial["operators"]
    result["projections"] = trial["projections"]
    result["layer_zero"] = g54_probe.compare_runs(reference, candidate, width, n)
    focus = g54_verify._focus(result, reference[0], candidate[0], left, right)
    result["focus_layer_zero"] = focus
    result["target_tensors_equal"] = left["mixed"][-1] == right["mixed"][-1] and all(
        left["capture"][k] == right["capture"][k] for k in ("k", "v", "logits")
    )
    result["exact"] = (
        result["same_outputs"]
        and result["same_warm_prefix"]
        and result["same_target_prompts"]
        and result["target_tensors_equal"]
        and all(all(row.values()) for row in result["layer_zero"]["shards"])
        and (trial["stream"] is None or (focus is not None and all(focus.values())))
    )
    return result


def verify(root):
    spec = _read(root / "plan.json")
    require(spec.get("g55") is True, "Expected a G5.5 archive")
    sequence, pool = trials(spec), topology(spec)
    cases, residents = [], {}
    for i, (source, suffix, stream) in enumerate(CASES):
        group = sequence[i * len(MASKS) : (i + 1) * len(MASKS)]
        by_arm = {t["arm"]: t for t in group}
        data, probes = {}, {}
        for arm, trial in by_arm.items():
            data[arm] = g53_verify._capture(root, spec, trial, residents)
            probes[arm] = _receipts(root, spec, trial, pool)

        def pair(a, b, by_arm=by_arm, data=data, probes=probes):
            return _comparison(
                root,
                by_arm[b],
                data[a],
                data[b],
                probes[a],
                probes[b],
                pool.rules[by_arm[b]["suffix"]],
                spec["background"],
            )

        comparisons = {arm: pair("native", arm) for arm in by_arm if arm != "native"}
        aligned = pair("native_candidate", "candidate")
        repeat = pair("candidate", "candidate_repeat")
        controls = comparisons["native_repeat"]["exact"] and comparisons["padded"]["exact"]
        first = group[0]
        cases.append(
            dict(
                source=source,
                owner=first["owner"],
                suffix=suffix,
                seed=first["seed"],
                stream=stream,
                shard_order=list(pool.route(first["owner"], suffix).order),
                comparisons=comparisons,
                candidate_vs_native_candidate=aligned,
                candidate_vs_repeat=repeat,
                controls_exact=controls,
                consistent=controls and aligned["exact"] and repeat["exact"],
                compatible=all(
                    comparisons[arm]["exact"] for arm in ("candidate", "candidate_repeat", "native_candidate")
                ),
            )
        )
    require(len({pid for pid, _ in residents.values()}) == len(residents), "Duplicate G5.5 worker PID")
    status = "G55_REVIEW"
    if all(c["consistent"] for c in cases):
        status = "G55_PASS" if all(c["compatible"] for c in cases) else "G55_CANDIDATE"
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
    raise SystemExit(0 if report["status"] == "G55_PASS" else 1)
