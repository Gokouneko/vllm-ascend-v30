# SPDX-License-Identifier: Apache-2.0
"""Run both native decoder schedules sequentially on the same P and D devices."""

from __future__ import annotations

import copy
import uuid

import launch_g1
from g1_verify import require
from g5_plan import save, trials
from g518_results import result_files
from g526_plan import DEPLOYMENTS


def compare(args, deploy):
    if not args.dry_run:
        launch_g1.create_output(args)
    order = sorted(DEPLOYMENTS, key=lambda name: DEPLOYMENTS[name] != args.chunks)
    print("G526 8192 append, 214 trials, deployment order", *order, flush=True)
    completed = []
    try:
        for stage in order:
            a = copy.copy(args)
            a.out = args.out / stage
            a.deployment_order = order
            a.chunks = DEPLOYMENTS[stage]
            a.long_prefill_token_threshold = 2048 if a.chunks == 4 else 0
            a.nonce = uuid.uuid4().hex
            trials(vars(a))
            require(deploy(a) == 0, f"Failed G5.26 {stage} deployment")
            completed.append(stage)
        if args.dry_run:
            return 0
        stage = "verify"
        from g526_verify import verify

        report = verify(args.out)
        save(args.out / "summary.json", report, compact=True)
        for path in result_files(args.out, stage="g526"):
            print(path)
    except (Exception, SystemExit, KeyboardInterrupt) as exc:
        if not args.dry_run:
            failure = dict(status="G526_FAIL", stage=stage, completed=completed, error_type=type(exc).__name__)
            save(args.out / "summary.json", failure)
            save(args.out / "failure.json", dict(**failure, error=str(exc)))
        raise
    print(report["status"], args.out / "summary.json")
    return 0 if report["status"] == "G526_PASS" else 1
