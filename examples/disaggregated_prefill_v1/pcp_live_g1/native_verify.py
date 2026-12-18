# SPDX-License-Identifier: Apache-2.0
"""Rebuild the native PCP comparison from raw captures on a NumPy-only host."""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from native_diff import logits_diff, measure
from native_plan import LENGTHS, STAGES, digest, partition, prompt, settings


@dataclass(frozen=True)
class Shape:
    hidden: int = 2048
    heads: int = 8
    dim: int = 128
    layers: int = 28
    block: int = 128


def read(path):
    return json.loads(path.read_text())


QWEN3 = Shape()


class Observation:
    def __init__(self, out, plan, pcp, length, repeat, shape):
        self.shape = shape
        self.length = length
        self.folder = out / f"pcp{pcp}" / f"{length}-{repeat}"
        self.ranks = [read(self.folder / f"rank{r}" / "rank.json") for r in range(pcp)]
        result = read(self.folder / "result.json")
        ids = prompt(length)
        self.token = result["token"]
        self.vocab = plan["vocab_size"]
        if result["prompt_sha256"] != digest(ids) or not 0 <= self.token < self.vocab:
            raise ValueError(f"Wrong request or output in {self.folder}")
        shared = ["hidden", "logits"] + [f"kv_{i}" for i in range(shape.layers)]
        for rank, row in enumerate(self.ranks):
            positions = row["positions"]
            pages = row["pages"]
            if not (
                (row["rank"], row["pcp"], row["length"]) == (rank, pcp, length)
                and row["sharded"] is (pcp == 2)
                and row["model"] == plan["model"]
                and row["vocab_size"] == self.vocab
                and row["qkv_rows"] == [length // pcp] * shape.layers
                and sorted(positions) == partition(length, pcp, rank)
                and row["token_ids"] == [ids[i] for i in positions]
                and len(pages) == len(set(pages)) == length // shape.block
                and min(pages) > 0
                and set(row["sha256"]) == set(shared).union(STAGES)
            ):
                raise ValueError(f"Invalid native prefill evidence in {self.folder}, rank {rank}")
        self.replica_diffs = [k for k in shared if len({r["sha256"][k] for r in self.ranks}) != 1]

    def _array(self, name, rank, shape, dtype=np.uint16):
        path = self.folder / f"rank{rank}" / f"{name}.bin"
        if path.stat().st_size != int(np.prod(shape)) * np.dtype(dtype).itemsize:
            raise ValueError(f"Invalid tensor size: {path}")
        data = np.memmap(path, mode="r", dtype=dtype, shape=shape)
        if hashlib.sha256(data).hexdigest() != self.ranks[rank]["sha256"][name]:
            raise ValueError(f"Invalid tensor digest: {path}")
        return data

    def tensor(self, name):
        s = self.shape
        if name == "logits":
            return self._array(name, 0, (self.vocab,), np.float32)
        if name == "hidden":
            return self._array(name, 0, (s.hidden,))
        if name.startswith("kv_"):
            return self._array(name, 0, (2, self.length, s.heads, s.dim))
        width = s.hidden + (2 * s.heads * s.dim if name == "qkv_output" else 0)
        restored = np.empty((self.length, width), dtype=np.uint16)
        for rank, row in enumerate(self.ranks):
            positions = row["positions"]
            restored[positions] = self._array(name, rank, (len(positions), width))
        return restored


def _compare(runs, shape):
    # Check both repeats and both cross-PCP pairs even when the first pair is identical.
    pairs = {"pcp1_repeat": (0, 1), "pcp2_repeat": (2, 3), "pcp1_vs_2_a": (0, 2), "pcp1_vs_2_b": (1, 3)}
    comparisons = {}
    for label, (i, j) in pairs.items():
        tokens = [runs[i].token, runs[j].token]
        comparisons[label] = dict(tokens=tokens, token_match=tokens[0] == tokens[1], tensors={})
    issues = []
    for idx, obs in enumerate(runs):
        if obs.replica_diffs:
            issues.append(f"{obs.folder.name} disagreeing replicas: {obs.replica_diffs}")
        if idx % 2 and _path(obs) != _path(runs[idx - 1]):
            issues.append(f"{obs.folder.name} execution mode changed between repeats")

    # Read each capture once. No assumption about rank-local token order or physical page order.
    order = [
        "qkv_input",
        "qkv_output",
        "kv_0",
        *STAGES[2:],
        *(f"kv_{i}" for i in range(1, shape.layers)),
        "hidden",
        "logits",
    ]
    for name in order:
        tensors = [run.tensor(name) for run in runs]
        if name == "logits":
            for run, logits in zip(runs, tensors):
                if logits[run.token] != np.max(logits):
                    issues.append(f"{run.folder.parent.name}/{run.folder.name} sampled token is not a logits maximum")
        for label, (i, j) in pairs.items():
            left, right = tensors[i], tensors[j]
            metrics = comparisons[label]["tensors"]
            if name.startswith("kv_"):
                for index, kind in enumerate(("k", "v")):
                    metrics[f"layer_{name[3:]}_{kind}"] = measure(left[index], right[index])
            else:
                metrics[name] = logits_diff(left, right) if name == "logits" else measure(left, right)
    for label, result in comparisons.items():
        tensors = result["tensors"]
        changed = [key for key, value in tensors.items() if value["different_values"]]
        result.update(first_observed_diff=next(iter(changed), None), changed_tensors=len(changed))
        if label.endswith("_repeat") and (changed or not result["token_match"]):
            issues.append(label)
    return comparisons, issues


def _path(obs):
    return [
        dict(rows=r["qkv_rows"][0], attention=r["attention"], runner=r["runner"], lm_head=r["lm_head"])
        for r in obs.ranks
    ]


def _compact(comparisons):
    summary = {}
    for label, result in comparisons.items():
        tensors = result["tensors"]
        keep = {*STAGES, "hidden", "logits", result["first_observed_diff"]}
        kv = {k: v for k, v in tensors.items() if k.startswith("layer_")}
        worst = max(kv, key=lambda k: kv[k]["relative_l2"] if kv[k]["relative_l2"] is not None else float("inf"))
        keep.add(worst)
        summary[label] = dict(
            **{k: v for k, v in result.items() if k != "tensors"},
            kv_changed=sum(bool(v["different_values"]) for v in kv.values()),
            kv_peak_relative_l2_tensor=worst,
            tensors={k: v for k, v in tensors.items() if k in keep},
        )
    return summary


def evaluate(out, *, full=False, shape=QWEN3, lengths=LENGTHS):
    plan = read(out / "plan.json")
    engines = [read(out / f"pcp{pcp}" / "engine.json") for pcp in (1, 2)]
    for pcp, engine in enumerate(engines, 1):
        if (
            engine["config"] != settings(plan["model"], pcp)
            or engine["devices"] != ",".join(map(str, plan["devices"][:pcp]))
            or engine["versions"] != engines[0]["versions"]
            or len(set(plan["devices"])) != 2
        ):
            raise ValueError(f"Inconsistent PCP={pcp} engine provenance")
    cases = []
    for length in lengths:
        runs = [Observation(out, plan, pcp, length, repeat, shape) for pcp in (1, 2) for repeat in range(2)]
        comparisons, issues = _compare(runs, shape)
        cases.append(
            dict(
                length=length,
                prompt_sha256=digest(prompt(length)),
                paths=[_path(runs[i]) for i in (0, 2)],
                issues=issues,
                comparisons=comparisons if full else _compact(comparisons),
            )
        )
    status = "NATIVE_MATCH"
    if any(c["changed_tensors"] or not c["token_match"] for case in cases for c in case["comparisons"].values()):
        status = "NATIVE_DIFF"
    if any(case["issues"] for case in cases):
        status = "NATIVE_REVIEW"
    return dict(status=status, plan=plan, versions=engines[0]["versions"], cases=cases)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--full", action="store_true", help="Include every layer's K and V metrics")
    args = parser.parse_args()
    report = evaluate(args.out, full=args.full)
    print(json.dumps(report, indent=2, allow_nan=False))
    raise SystemExit(int(report["status"] == "NATIVE_REVIEW"))
