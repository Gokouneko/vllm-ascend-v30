# SPDX-License-Identifier: Apache-2.0
"""Compare repeated native, split and padded appends using the pages actually read by the next turn."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import g5_verify
import g53_numeric
from g1_verify import require
from g2_verify import _read
from g5_plan import resolve, topology, trial_dir, trials
from g51_verify import _residency
from g53_plan import ARMS, CASES
from review_g52 import _compare, trajectory


def _capture(root, spec, trial, residents):
    record, turns = g5_verify.verify_trial(root, spec, trial)
    folder = trial_dir(root, trial)
    route = resolve(topology(spec), trial, trial["suffix"])
    _residency(folder, route, residents)
    worker = _read(folder / "worker.json")
    receipt = _read(folder / "g53-reuse.json")
    require(
        worker["g53_arm"] == trial["arm"] == _read(folder / "entry.json")["g53_arm"]
        and receipt.get("pages_match") is True
        and receipt.get("request") == worker["reuse_request"]
        and receipt.get("append_request") == worker["request"],
        "Mismatched G5.3 arm, reuse request or history pages",
    )
    mixed = worker["g53_mixed_logits"]
    require(isinstance(mixed, list) and len(mixed) == spec["background"] + 1, "Missing mixed logits rows")
    data = trajectory(trial, record, turns, worker, trial["seed"])
    data.update(
        mixed=mixed,
        top1=worker["top1"],
        capture=dict(
            suffix=trial["suffix"],
            vocab_size=record["vocab_size"],
            k=receipt["k"],
            v=receipt["v"],
            logits=receipt["logits"],
            reuse_first=turns["reuse"]["output_ids"][0],
        ),
    )
    return data


def _logits(store, left, right, i, j):
    return g53_numeric.logits_pair(
        store, left["mixed"][i], right["mixed"][j], left["capture"]["vocab_size"], left["top1"][i], right["top1"][j]
    )


def _comparison(store, trial, left, right):
    result = _compare(trial["owner"], trial["suffix"], left, right)
    result["same_outputs"] = not result["background"] and not any(v["changed"] for v in result["targets"].values())
    result["same_target_prompts"] = all(v["same_prompt"] for v in result["targets"].values())
    result["numeric"] = g53_numeric.compare(store, left["capture"], right["capture"])
    result["append_logits"] = _logits(store, left, right, -1, -1)
    stream = trial["stream"]
    if stream is not None:
        a, b = left["steps"][stream], right["steps"][stream]
        focus = dict(left=a, right=b, comparable=False, logits=None)
        if len(a) == len(b) == 1 and a[0]["position"] == b[0]["position"]:
            n = a[0]["position"]
            # A shifted row may still be the same logical stream. Keep both row numbers in the report.
            if left["outputs"][stream][:n] == right["outputs"][stream][:n]:
                focus.update(comparable=True, logits=_logits(store, left, right, a[0]["slot"], b[0]["slot"]))
        result["focus"] = focus
    return result


def verify(root):
    spec = _read(root / "plan.json")
    require(spec.get("g53") is True, "Expected a G5.3 archive")
    sequence = trials(spec)
    residents, cases = {}, []
    review = False
    for i, (source, suffix, stream) in enumerate(CASES):
        group = sequence[i * len(ARMS) : (i + 1) * len(ARMS)]
        trial = group[0]
        data = {t["arm"]: _capture(root, spec, t, residents) for t in group}
        store = root / "g53-values"
        comparisons = {}
        for arm in ARMS[1:]:
            diff = _comparison(store, trial, data["native"], data[arm])
            comparisons[arm] = diff
            if not (diff["same_outputs"] and diff["same_target_prompts"] and diff["same_warm_prefix"]):
                review = True
        repeat = _compare(trial["owner"], suffix, data["split"], data["split_repeat"])
        cases.append(
            dict(
                source=source,
                owner=trial["owner"],
                suffix=suffix,
                stream=stream,
                seed=trial["seed"],
                comparisons=comparisons,
                split_vs_repeat=repeat,
            )
        )
    require(len({pid for pid, _ in residents.values()}) == len(residents), "Duplicate G5.3 worker PID")
    return dict(
        status="G53_REVIEW" if review else "G53_PASS",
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
    raise SystemExit(0 if report["status"] == "G53_PASS" else 1)
