# SPDX-License-Identifier: Apache-2.0
"""Replay layer 0 on D during one native G1 append, optionally adding B2 and split C controls."""

from __future__ import annotations

import json
import signal
import sys

import launch_g1
from g1_verify import compare_tensor, require, validate_arm
from g11_compare import trace_for

CONTROLS = ("native_vs_A", "A_vs_A2")
CONTRASTS = ("A_vs_B", "C1_vs_C2", "A_vs_C1", "B_vs_C2", "A_vs_C2")


def baseline(out):
    """Check the original request, sampler and replay independently of the worker's status."""
    folder = out / "B1"
    rows, summary = validate_arm(folder, json.loads((out / "config.json").read_text()))
    worker = summary["worker"]
    logits = folder / "logits.bin"
    sample = compare_tensor(logits, logits, (worker["vocab_size"],), bf16=False)["top1"][0]
    require(sample == rows[1]["output_ids"][0], "B1 logits do not match the first append token")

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


def diagnostics(out, modes):
    """Collect compact JSON evidence even if the service died before the final check."""
    evidence = {}
    for mode in modes:
        records = {}
        for name in ("skipped", "entry", "ready", "open", "worker", "helper", "shadow", "replay"):
            path = out / mode / f"{name}.json"
            if path.is_file():
                try:
                    records[name] = json.loads(path.read_text())
                except (OSError, ValueError) as exc:
                    records[name] = {"error": str(exc)}
        if records:
            evidence[mode] = records
    return evidence


def main(argv=None):
    a = launch_g1.parse(argv, replay=True)
    import run

    modes = launch_g1.MODES if a.helper_device is not None else ("B1",)
    print(f"G1.1 {', '.join(modes)}. Replay on D only. 8161 → 12288 → 12416 prompt tokens, 32 greedy outputs each.")
    if not a.dry_run:
        launch_g1.create_output(a)
    stage = "preflight"
    report = {}
    try:
        if not a.dry_run:
            launch_g1.preflight(a)
        for mode in modes:
            stage = mode
            launch_g1.run_mode(a, mode, worker_cls="g11_worker.G11Worker")
            if mode == "B1" and not a.dry_run:
                report = baseline(a.out)
        if a.dry_run:
            return
        if a.helper_device is not None:
            stage = "controls"
            from g11_compare import add_controls

            add_controls(a.out, report)
    except (Exception, SystemExit) as exc:
        if a.dry_run:
            raise
        report.update(
            status="G11_FAIL",
            stage=stage,
            error=f"{type(exc).__name__}: {exc}",
            diagnostics=diagnostics(a.out, modes),
        )
        print(report["error"], file=sys.stderr)
    run.save(a.out / "report.json", report)
    print(f"{report['status']}  {a.out}/report.json")
    if "replay" in report:
        print(f"Replay patterns: {report['replay']['findings']}")
    if "g1" in report:
        print(f"Original G1 checks: {report['g1']['status']}")
    if report["status"] not in ("G11_MATCH", "G11_DIFF"):
        raise SystemExit(1)
    (a.out / "SUCCESS").touch()


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    try:
        main()
    except KeyboardInterrupt:
        sys.exit(130)
