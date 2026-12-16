# SPDX-License-Identifier: Apache-2.0
"""Replay layer 0 on D during one native G1 append, optionally adding B2 and split C controls."""

from __future__ import annotations

import json
import signal
import sys

import launch_g1
from g1_verify import require
from g11_compare import load_b1, trace_for

CONTROLS = ("native_vs_A", "A_vs_A2")
CONTRASTS = ("A_vs_B", "C1_vs_C2", "A_vs_C1", "B_vs_C2", "A_vs_C2")


def baseline(out):
    """Check the original request, sampler and replay independently of the worker's status."""
    folder = out / "B1"
    summary = load_b1(out)
    worker = summary["worker"]
    replay = json.loads((folder / "replay.json").read_text())
    require(
        replay["request"] == worker["request"] and replay["prompt_sha256"] == worker["prompt_sha256"],
        "replay belongs to a different append",
    )
    require(replay["layer"] == 0 and replay["capture"] and replay["reference"], "missing layer 0 replay evidence")
    capture = replay["capture"]
    require(
        (capture["query_length"], capture["kv_length"], capture["block_size"]) == (4096, 12288, 128),
        "Unexpected replay dimensions",
    )
    positions = {r["abs_position"] for r in replay["reference"]}
    require({8192, 8195, 10239, 10240, 12287} <= positions, "Missing FP64 reference rows")
    changed = set()
    projected = {}
    for side in ("D", "H"):
        trace = trace_for(summary, side)
        projected[side] = trace["attention"] == trace["o_input"]
        require(replay["findings"][side], f"missing {side} finding")
        for name in (*CONTROLS, *CONTRASTS):
            count = replay["comparisons"][name][side]["different_values"]
            require(type(count) is int and count >= 0, f"bad difference count for {name}/{side}")
            if count:
                changed.add(name)
    status = "G11_INVALID" if changed.intersection(CONTROLS) else "G11_DIFF" if changed else "G11_MATCH"
    require(status == replay["status"], "inconsistent layer 0 replay status")
    if not all(projected.values()):
        status = "G11_INVALID"
    return dict(status=status, B1=summary, replay=replay, native_attention_equals_o_input=projected)


def main(argv=None):
    from g11_compare import add_controls

    launch_g1.run_replay(
        argv,
        version="G1.1",
        description=__doc__,
        worker_cls="g11_worker.G11Worker",
        baseline=baseline,
        add_controls=add_controls,
    )


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    try:
        main()
    except KeyboardInterrupt:
        sys.exit(130)
