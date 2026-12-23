# SPDX-License-Identifier: Apache-2.0
"""Audit G5.5 trial pairs and tied greedy selections on CPU without exporting tensors or token IDs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import g53_verify
import g55_verify
import review_g53
from g1_verify import require
from g2_verify import _read
from g5_plan import topology, trials
from g55_plan import CASES, MASKS

PAIRS = (
    ("native", "candidate"),
    ("split", "candidate"),
    ("qkv_out_gate", "candidate"),
    ("qkv", "candidate"),
    ("out_mlp", "candidate"),
    ("native", "split"),
)


def _pair(store, result, left, right, stream):
    """Report directly compared evidence. The first arm supplies the reference for relative errors."""
    winners = review_g53._comparison(store, left, right, stream)
    selected = {
        "append": result["append_logits"],
        "reuse": result["numeric"]["reuse_logits"],
        "focus": result.get("focus", {}).get("logits"),
    }
    for name, metrics in selected.items():
        sample = winners[name]
        require((metrics is None) == (sample is None), "Inconsistent focus alignment")
        if sample is not None:
            require(sample["output_match"] == metrics["output_match"], "Mismatched sampler selection")
            for key in ("different_values", "max_abs", "relative_l2"):
                sample[key] = metrics[key]

    # A changed physical slot is fine. An ambiguous assignment or changed input history is not comparable.
    unmatched, changed = [], []
    for i in range(len(left["outputs"])):
        aligned = (
            winners["focus"] if i == stream else review_g53._focus(store, left["capture"]["vocab_size"], left, right, i)
        )
        if aligned is None:
            unmatched.append(i)
        elif not aligned["logits_equal"]:
            changed.append(i)
    return dict(
        **winners,
        trials=result["trials"],
        context=result["context"],
        targets=result["targets"],
        background=result["background"],
        same_outputs=result["same_outputs"],
        same_target_prompts=result["same_target_prompts"],
        changed_kv_tensors=result["numeric"]["changed_kv_tensors"],
        target_tensors_equal=result["target_tensors_equal"],
        layer_zero_shards=result["layer_zero"]["shards"],
        focus_layer_zero=result["focus_layer_zero"],
        incomparable_decode_streams=unmatched,
        changed_comparable_decode_logits=changed,
        exact=result["exact"],
    )


def review(root):
    # Recheck the saved results, including every K/V digest, even when the original status is G55_CANDIDATE.
    summary = g55_verify.verify(root)
    require(summary == _read(root / "summary.json"), "Rebuilt G5.5 summary differs from the saved summary")
    spec = _read(root / "plan.json")
    sequence, pool = trials(spec), topology(spec)
    store = root / "g53-values"
    cases, residents = [], {}
    for i, (source, suffix, stream) in enumerate(CASES):
        group = sequence[i * len(MASKS) : (i + 1) * len(MASKS)]
        by_arm = {t["arm"]: t for t in group}
        data, probes = {}, {}
        for arm, trial in by_arm.items():
            row = data[arm] = g53_verify._capture(root, spec, trial, residents)
            probes[arm] = g55_verify._receipts(root, spec, trial, pool)
            # The main verifier only reads the append and focus logits. Check every physical decode row too.
            for slot in range(spec["background"]):
                g53_verify._logits(store, row, row, slot, slot)

        comparisons = {}
        case = summary["cases"][i]
        for a, b in PAIRS:
            if a == "native":
                result = case["comparisons"][b]
            else:
                result = g55_verify._comparison(
                    root, by_arm[b], data[a], data[b], probes[a], probes[b], pool.rules[suffix], spec["background"]
                )
            comparisons[f"{a}_vs_{b}"] = _pair(store, result, data[a], data[b], stream)
        cases.append(
            dict(
                source=source,
                owner=case["owner"],
                suffix=suffix,
                stream=stream,
                controls_exact=case["controls_exact"],
                consistent=case["consistent"],
                compatible=case["compatible"],
                comparisons=comparisons,
            )
        )
    return dict(summary_verified=True, status=summary["status"], linear_backend=summary["linear_backend"], cases=cases)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--out", type=Path, help="New JSON path. Defaults to stdout.")
    args = parser.parse_args()
    if args.out is not None and args.out.exists():
        parser.error("Output already exists. Choose a new file.")
    try:
        data = json.dumps(review(args.root), allow_nan=False, indent=2)
        if args.out is None:
            print(data)
        else:
            with args.out.open("x") as output:
                print(data, file=output)
    except (OSError, ValueError, KeyError, TypeError, IndexError) as exc:
        parser.exit(1, f"G5.5 review failed ({type(exc).__name__}). Check the archive, summary and output file.\n")


if __name__ == "__main__":
    main()
