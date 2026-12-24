# SPDX-License-Identifier: Apache-2.0
"""Time local append phases and compare repeated native and layer-synchronized PCP trials."""

from __future__ import annotations

import argparse
import json
from math import isfinite
from pathlib import Path

import g515_verify
from g1_verify import require
from g513_verify import verify_repeats
from g516_window import window_metrics


def ttft_phases(worker, turns):
    # Client and worker share a host monotonic clock. No extra device synchronization.
    trace = worker.get("g516")
    request = turns["append"]
    keys = ("worker_entry_ns", "mixed_start_ns", "logits_ready_ns")
    mixed = worker.get("mixed_ms")
    require(
        isinstance(trace, dict)
        and all(type(trace.get(k)) is int for k in keys)
        and type(mixed) in (int, float)
        and isfinite(mixed)
        and mixed > 0,
        "Missing or invalid G5.16 append clocks",
    )
    entry, start, ready = (trace[k] for k in keys)
    send, first = request["send_ns"], request["first_ns"]
    # mixed_ms is a difference of monotonic nanoseconds recorded by MixedAppend.model_step.
    end = start + round(mixed * 1e6)
    require(send <= entry <= start < end <= ready <= first, "G5.16 phases outside append TTFT or out of order")
    return dict(
        append_to_worker_ms=(entry - send) / 1e6,
        worker_to_mixed_ms=(start - entry) / 1e6,
        mixed_to_logits_ms=(ready - end) / 1e6,
        logits_to_first_ms=(first - ready) / 1e6,
    )


def _observe(root, spec, pool, trial, residents, active, task):
    data, traces = g515_verify._observe(root, spec, pool, trial, residents, active, task)
    result, _, turns = data
    worker, _ = traces
    result["timing"].update(ttft_phases(worker, turns), **window_metrics(turns))
    return data, traces


def verify(root):
    return verify_repeats(root, "G516", _observe)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    report = verify(parser.parse_args().root)
    print(json.dumps(report, separators=(",", ":"), allow_nan=False))
    raise SystemExit(0 if report["status"] == "G516_PASS" else 1)
