# SPDX-License-Identifier: Apache-2.0
"""Read G1 result directories locally and split BF16 errors by owner, K/V and boundary. Requires NumPy."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

SHAPE = (2, 4096, 8, 128)
HALF = 2048
BLOCK = 128
START = 8192


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def raw(path, dtype, shape):
    if path.stat().st_size != np.dtype(dtype).itemsize * int(np.prod(shape)):
        raise ValueError(f"Unexpected byte count in {path}")
    return np.memmap(path, dtype=dtype, shape=shape, mode="r")


def l2(error, reference):
    return float(np.sqrt(error / reference)) if reference else (None if error else 0.0)


def measure(a, b, offset):
    # The G1 dump stores the high 16 bits of each IEEE float, in little-endian order.
    x, y = [(z.astype("<u4") << 16).view("<f4") for z in (a, b)]
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("Non-finite BF16 cache value")
    different = a != b
    rows = different.reshape(len(a), -1).any(axis=1)
    err = np.subtract(x, y, dtype=np.float64)
    np.square(err, out=err)
    energy = err.sum(axis=(1, 2))
    ref = np.square(x, dtype=np.float64).sum(axis=(1, 2))

    # Compare the first and last blocks with the interior, without averaging percentages.
    def part(s):
        return l2(energy[s].sum(), ref[s].sum())

    peak = np.unravel_index(int(err.argmax()), err.shape)
    count = int(different.sum())
    return dict(
        absolute_start=START + offset,
        different_values=count,
        values=int(different.size),
        different_positions=int(rows.sum()),
        first_abs_position=START + offset + int(rows.argmax()) if count else None,
        max_abs=float(np.sqrt(err[peak])),
        # Signed zeros can differ in bits without a nonzero numerical error.
        max_at=[START + offset + int(peak[0]), int(peak[1]), int(peak[2])] if err[peak] > 0 else None,
        relative_l2=part(slice(None)),
        first_block_l2=part(slice(BLOCK)),
        interior_l2=part(slice(BLOCK, -BLOCK)),
        last_block_l2=part(slice(-BLOCK, None)),
    )


def layer_pair(left, right, layer):
    name = f"layer-{layer:02d}.bin"
    a, b = (raw(folder / name, "<u2", SHAPE) for folder in (left, right))
    return {
        side + "_" + kind: measure(a[i, start : start + HALF], b[i, start : start + HALF], start)
        for side, start in (("D", 0), ("H", HALF))
        for i, kind in enumerate(("K", "V"))
    }


def logit_pair(left, right, vocab):
    a, b = [raw(folder / "logits.bin", "<f4", (vocab,)) for folder in (left, right)]
    valid = np.isfinite(a)
    if (
        valid.sum() < 2
        or not np.array_equal(valid, np.isfinite(b))
        or not (np.isneginf(a[~valid]).all() and np.isneginf(b[~valid]).all())
    ):
        raise ValueError("Invalid logits or incompatible masking")

    def ranked(z):
        i, j = np.argsort(-z, kind="stable")[:2]
        return dict(top1=int(i), top2=int(j), margin=float(z[i]) - float(z[j]))

    left_rank, right_rank = ranked(a), ranked(b)
    delta = float(np.abs(a[valid].astype(np.float64) - b[valid]).max())
    return dict(
        left=left_rank,
        right=right_rank,
        max_abs=delta,
        reference_margin_gt_twice_max_abs=left_rank["margin"] > 2 * delta,
    )


def outputs(folder, arm):
    rows = [json.loads(line) for line in (folder / "requests.jsonl").read_text().splitlines() if line.strip()]
    if len(rows) != 3:
        raise ValueError(f"Incomplete turns in {folder}")
    results = []
    for r, t in zip(rows, arm["turns"]):
        ids = r["output_ids"]
        hash_ids = hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest()
        if len(ids) != 32 or hash_ids != t["output_sha256"] or r["request_id"] != t["request_id"]:
            raise ValueError(f"Request or output digest mismatch in {folder}")
        results.append(
            dict(
                turn=r["turn"],
                distinct_ids=len(set(ids)),
                most_frequent_count=max(ids.count(x) for x in set(ids)),
                output_sha256=hash_ids,
            )
        )
    return results


def profile(folder):
    report = read(folder / "report.json")
    if report.get("status") not in ("G1_PASS", "G1_REVIEW"):
        raise ValueError("Expected completed, validated G1 runs")
    arms = report["arms"]
    for name in ("B1", "B2", "C"):
        if read(folder / name / "worker.json") != arms[name]["worker"]:
            raise ValueError(f"worker.json does not match the report for {name}")
    left, right = folder / "B1", folder / "C"
    if arms["B1"]["worker"]["prompt_sha256"] != arms["C"]["worker"]["prompt_sha256"]:
        raise ValueError("Cannot compare different append prompts")
    layers = [layer_pair(left, right, index) for index in range(28)]
    original = report["comparisons"]["B1_vs_C"]
    for index, groups in enumerate(layers):
        if max(m["max_abs"] for m in groups.values()) != original["layers"][index]["max_abs"]:
            raise ValueError(f"Layer {index} peak error differs from report.json")
    logits = logit_pair(left, right, arms["B1"]["worker"]["vocab_size"])
    if (
        logits["max_abs"] != original["logits"]["max_abs"]
        or [logits[s]["top1"] for s in ("left", "right")] != original["logits"]["top1"]
    ):
        raise ValueError("Logits do not match report.json")
    stats = {}
    for side in layers[0]:
        first = next((i for i, group in enumerate(layers) if group[side]["different_values"]), None)
        stats[side] = dict(
            first_different_layer=first, first_layer_metrics=layers[first][side] if first is not None else None
        )
    return dict(
        source_status=report["status"],
        prompt_sha256=arms["C"]["worker"]["prompt_sha256"],
        prefix_sha256=arms["C"]["worker"]["prefix_sha256"],
        logits=logits,
        outputs={k: outputs(folder / k, arms[k]) for k in ("B1", "B2", "C")},
        per_half=stats,
        layers=layers,
    )


def exact_repeat(left, right):
    def equal(name):
        with (left / "C" / name).open("rb") as a, (right / "C" / name).open("rb") as b:
            while True:
                x, y = a.read(1 << 20), b.read(1 << 20)
                if x != y:
                    return False
                if not x:
                    return True

    return dict(
        different_C_layers=[i for i in range(28) if not equal(f"layer-{i:02d}.bin")],
        identical_C_logits=equal("logits.bin"),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path, nargs="+", help="One or two original B1/B2/C result roots")
    parser.add_argument(
        "--out", type=Path, default=Path("g1-detail.json"), help="New JSON file (default: g1-detail.json)"
    )
    a = parser.parse_args()
    if len(a.runs) > 2 or len({p.resolve() for p in a.runs}) != len(a.runs):
        parser.error("Specify one or two distinct result directories")
    for root in a.runs:
        if not (root / "report.json").is_file():
            parser.error(f"Expected a G1 directory with report.json and B1/B2/C subdirectories: {root}")
    if a.out.exists():
        parser.error(f"Choose a fresh --out path, {a.out} exists")
    data = {"runs": [profile(root) for root in a.runs]}
    if len(a.runs) == 2:
        x, y = data["runs"]
        if (x["prompt_sha256"], x["prefix_sha256"]) == (y["prompt_sha256"], y["prefix_sha256"]):
            data["repeat"] = exact_repeat(*a.runs)
        else:
            data["repeat"] = "different inputs or cached prefix"
    payload = json.dumps(data, indent=2, allow_nan=False)
    with a.out.open("x", encoding="utf-8") as handle:
        handle.write(payload + "\n")
    print(f"Wrote {a.out} (diagnostics only, original G1 status unchanged)")


if __name__ == "__main__":
    main()
