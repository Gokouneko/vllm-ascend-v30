# SPDX-License-Identifier: Apache-2.0
"""Audit tied maxima and repeated captures in an existing G5.3 archive on CPU."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import g53_numeric
import g53_verify
import numpy as np
from g1_verify import require
from g2_verify import _read
from g5_plan import trials
from g53_plan import ARMS, CASES


def _side(vector, winner, other):
    best = vector.max()
    require(vector[winner] == best, "Recorded output is not a maximum")
    # Rank 1 includes all tied maxima, regardless of vocabulary order.
    candidate = vector[other]
    return dict(
        top_count=int(np.count_nonzero(vector == best)),
        margin=float(best) - float(np.partition(vector, -2)[-2]),
        other_winner_rank=1 + int(np.count_nonzero(vector > candidate)),
        other_winner_gap=float(best) - float(candidate),
        other_winner_is_max=bool(candidate == best),
    )


def _winners(store, vocab, a, b, x, y):
    """Compare the two observed selections, even when a selection differs from the first argmax."""
    require(type(vocab) is int and vocab >= 2, "Invalid vocabulary size")
    require(all(type(token) is int and 0 <= token < vocab for token in (x, y)), "Invalid recorded output")
    left, right = g53_numeric._pair(store, a, b, (vocab,), np.float32)
    require(np.isfinite(left).all() and np.isfinite(right).all(), "Non-finite logits")
    return dict(
        logits_equal=a == b,
        output_match=x == y,
        shared_maxima=int(np.count_nonzero((left == left.max()) & (right == right.max()))),
        left=_side(left, x, y),
        right=_side(right, y, x),
    )


def _focus(store, vocab, left, right, stream):
    if stream is None:
        return None
    a, b = left["steps"][stream], right["steps"][stream]
    if len(a) != 1 or len(b) != 1 or a[0]["position"] != b[0]["position"]:
        return None
    position = a[0]["position"]
    x, y = left["outputs"][stream], right["outputs"][stream]
    if left["prompts"][stream] != right["prompts"][stream] or x[:position] != y[:position]:
        return None
    # The physical row can change even when the logical trajectory is the same.
    i, j = a[0]["slot"], b[0]["slot"]
    winners = _winners(store, vocab, left["mixed"][i], right["mixed"][j], x[position], y[position])
    winners.update(position=position, slots=[i, j])
    return winners


def _comparison(store, left, right, stream):
    a, b = left["capture"], right["capture"]
    vocab = a["vocab_size"]
    require(vocab == b["vocab_size"] and a["suffix"] == b["suffix"], "Mismatched G5.3 dimensions")
    # verify() checked all referenced K/V files against their digests, including repeated split arms.
    differences = {}
    for field in ("k", "v"):
        require(len(a[field]) == len(b[field]) > 0, "Incomplete K/V recording")
        changed = [i for i, (x, y) in enumerate(zip(a[field], b[field])) if x != y]
        differences[f"{field}_equal"] = not changed
        differences[f"changed_{field}_layers"] = changed
    return dict(
        **differences,
        same_warm_prefix=left["prefix"] == right["prefix"],
        same_append_prompt=left["targets"]["append"][0] == right["targets"]["append"][0],
        same_reuse_prompt=left["targets"]["reuse"][0] == right["targets"]["reuse"][0],
        append=_winners(
            store,
            vocab,
            left["mixed"][-1],
            right["mixed"][-1],
            left["targets"]["append"][1][0],
            right["targets"]["append"][1][0],
        ),
        reuse=_winners(store, vocab, a["logits"], b["logits"], a["reuse_first"], b["reuse_first"]),
        focus=_focus(store, vocab, left, right, stream),
    )


def review(root):
    summary = g53_verify.verify(root)
    require(summary == _read(root / "summary.json"), "Rebuilt G5.3 summary differs from the saved summary")
    spec = _read(root / "plan.json")
    store = root / "g53-values"
    sequence = trials(spec)
    residents, cases = {}, []
    for i, (source, suffix, stream) in enumerate(CASES):
        group = sequence[i * len(ARMS) : (i + 1) * len(ARMS)]
        data = {t["arm"]: g53_verify._capture(root, spec, t, residents) for t in group}
        cases.append(
            dict(
                source=source,
                owner=group[0]["owner"],
                suffix=suffix,
                stream=stream,
                comparisons={arm: _comparison(store, data["native"], data[arm], stream) for arm in ARMS[1:]},
                split_vs_repeat=_comparison(store, data["split"], data["split_repeat"], stream),
            )
        )
    return dict(summary_verified=True, status=summary["status"], cases=cases)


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
        parser.exit(1, f"G5.3 review failed ({type(exc).__name__}). Check the archive, summary and output file.\n")


if __name__ == "__main__":
    main()
