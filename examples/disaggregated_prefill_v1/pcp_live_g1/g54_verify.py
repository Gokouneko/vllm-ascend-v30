# SPDX-License-Identifier: Apache-2.0
"""Check per-rank projection controls and compare layer-zero shards, reused KV and selected logits."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import g53_verify
import g54_probe
from g1_verify import LAYERS, require
from g2_verify import _read
from g5_plan import resolve, topology, trial_dir, trials
from g54_plan import CASES, MASKS, MODULES
from review_g52 import _compare


def _receipts(root, spec, trial, pool):
    folder = trial_dir(root, trial)
    route = resolve(pool, trial, trial["suffix"])
    n, mask = spec["background"], trial["projections"]
    result = []
    for rank, device in enumerate(route.order):
        record = _read(folder / (f"helper-{device}.json" if rank else "worker.json"))
        evidence = record.get("g54")
        rows = n + route.tokens if mask else route.shard + (0 if rank else n)
        offset = n + rank * route.shard if rank and mask and trial["arm"] != "qkv_zero" else 0
        counts = {name: LAYERS if name in mask else 0 for name in MODULES}
        require(
            isinstance(evidence, dict)
            and evidence.get("arm") == trial["arm"]
            and evidence.get("projections") == mask
            and evidence.get("rows") == rows
            and evidence.get("offset") == offset
            and evidence.get("counts") == counts
            and "layer_zero" in evidence,
            f"Wrong G5.4 projection evidence on D{device}",
        )
        result.append(evidence["layer_zero"])
    return result


def _focus(result, reference, candidate, left, right):
    """Compare the same logical decode even if the runner moved it to a different slot."""
    focus = result.get("focus")
    if not focus or not focus["comparable"]:
        return None
    i, j = focus["left"][0]["slot"], focus["right"][0]["slot"]
    a, b = reference["decode"][i], candidate["decode"][j]
    first = {key: a[key] == b[key] for key in g54_probe.FIELDS}
    first["logits_equal"] = left["mixed"][i] == right["mixed"][j]
    return first


def verify(root):
    spec = _read(root / "plan.json")
    require(spec.get("g54") is True, "Expected a G5.4 archive")
    sequence, pool = trials(spec), topology(spec)
    cases, residents = [], {}
    review = False
    for i, (source, suffix, stream) in enumerate(CASES):
        group = sequence[i * len(MASKS) : (i + 1) * len(MASKS)]
        data, probes, comparisons = {}, {}, {}
        for trial in group:
            arm = trial["arm"]
            data[arm] = g53_verify._capture(root, spec, trial, residents)
            probes[arm] = _receipts(root, spec, trial, pool)
        first = group[0]
        reference, native = probes["native"][0], data["native"]
        width = pool.rules[suffix]
        for trial in group[1:]:
            arm = trial["arm"]
            candidate = data[arm]
            result = g53_verify._comparison(root / "g53-values", trial, native, candidate)
            result["projections"] = trial["projections"]
            result["layer_zero"] = g54_probe.compare(reference, probes[arm], width, spec["background"])
            result["focus_layer_zero"] = _focus(result, reference, probes[arm][0], native, candidate)
            result["target_tensors_equal"] = native["mixed"][-1] == candidate["mixed"][-1] and all(
                native["capture"][k] == candidate["capture"][k] for k in ("k", "v", "logits")
            )
            comparisons[arm] = result
            if not (
                result["same_outputs"]
                and result["same_warm_prefix"]
                and result["same_target_prompts"]
                and result["target_tensors_equal"]
                and all(all(row.values()) for row in result["layer_zero"]["shards"])
                and (stream is None or (result["focus_layer_zero"] and all(result["focus_layer_zero"].values())))
            ):
                review = True
        split, repeat = data["split"], data["split_repeat"]
        cases.append(
            dict(
                source=source,
                owner=first["owner"],
                suffix=suffix,
                seed=first["seed"],
                stream=stream,
                shard_order=list(pool.route(first["owner"], suffix).order),
                comparisons=comparisons,
                split_vs_repeat=_compare(first["owner"], suffix, split, repeat),
                split_kv_repeat_equal=all(split["capture"][k] == repeat["capture"][k] for k in ("k", "v")),
            )
        )
    require(len({pid for pid, _ in residents.values()}) == len(residents), "Duplicate G5.4 worker PID")
    return dict(
        status="G54_REVIEW" if review else "G54_PASS",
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
    raise SystemExit(0 if report["status"] == "G54_PASS" else 1)
