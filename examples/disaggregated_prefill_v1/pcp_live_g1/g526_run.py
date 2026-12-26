# SPDX-License-Identifier: Apache-2.0
"""Run both native decoder schedules sequentially on the same P and D devices."""

from __future__ import annotations

import copy
import uuid

import launch_g1
from g1_verify import require
from g5_plan import save, trials
from g5_sweeps import chunk_stage
from g518_results import result_files
from g526_plan import deployments, threshold


def compare(args, deploy):
    schedules = deployments(vars(args))
    experiment = "g530" if getattr(args, "g530_profile", False) else chunk_stage(vars(args))
    label = experiment.upper()
    if not args.dry_run:
        launch_g1.create_output(args)
    order = sorted(schedules, key=lambda name: schedules[name] != args.chunks)
    print(f"{label} 8192 append, 214 trials, deployment order", *order, flush=True)
    completed = []
    try:
        for stage in order:
            a = copy.copy(args)
            a.out = args.out / stage
            a.deployment_order = order
            a.chunks = schedules[stage]
            a.long_prefill_token_threshold = threshold(a.chunks)
            a.nonce = uuid.uuid4().hex
            trials(vars(a))
            require(deploy(a) == 0, f"Failed {label} {stage} deployment")
            completed.append(stage)
        if args.dry_run:
            return 0
        stage = "verify"
        if experiment == "g530":
            from g530_verify import verify
        else:
            from g526_verify import verify

        report = verify(args.out)
        save(args.out / "summary.json", report, compact=True)
        for path in result_files(args.out, stage=experiment):
            print(path)
    except (Exception, SystemExit, KeyboardInterrupt) as exc:
        if not args.dry_run:
            failure = dict(status=f"{label}_FAIL", stage=stage, completed=completed, error_type=type(exc).__name__)
            save(args.out / "summary.json", failure)
            save(args.out / "failure.json", dict(**failure, error=str(exc)))
        raise
    print(report["status"], args.out / "summary.json")
    return 0 if report["status"] == f"{label}_PASS" else 1
