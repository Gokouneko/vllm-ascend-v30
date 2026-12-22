# SPDX-License-Identifier: Apache-2.0
"""Compare native and PCP appends under one-step and two-step decoder schedules."""

from __future__ import annotations

import copy
import json
import signal
import sys
from functools import partial

import g2_bootstrap
import g2_client
import g4j_plan
import launch_g1
import launch_g22
from g22_plan import cache_salt, trial_dir
from launch_g21 import _save

DEPLOYMENTS = {"single": 1, "chunked": 2}


def _args(parser):
    parser.set_defaults(experiment="G4J", bg_output=128, pairs=g4j_plan.PAIRS, lengths=[g4j_plan.SUFFIX])
    parser.add_argument(
        "--only", choices=("both", *DEPLOYMENTS), default="both", help="Deployments to run in a new OUT"
    )


def _deployment(args, name):
    a = copy.copy(args)
    a.out = args.out / name
    a.deployment = name
    a.chunks = DEPLOYMENTS[name]
    a.backgrounds = g4j_plan.backgrounds(a.chunks)
    a.long_prefill_token_threshold = g4j_plan.SUFFIX // a.chunks if a.chunks > 1 else 0
    return a


def _prepare(a, mode, root, *, plan):
    for trial in g4j_plan.trials(plan):
        for j in range(trial["chunks"]):
            g4j_plan.chunk_dir(root, trial, j).mkdir(parents=True)
    _save(root / "g22.json", plan)


async def _workload(a, mode, root):
    plan = json.loads((root / "g22.json").read_text())
    trials = g4j_plan.trials(plan)
    for trial in trials:
        index = trial["index"]
        folder = trial_dir(root, trial)
        _save(root / "current.json", trial)
        print(
            f"G4J {a.deployment} trial {index + 1}/{len(trials)}  {trial['phase']} pair={trial['pair']}  "
            f"input={trial['g4c_stream']}  background={trial['background']}  mode={trial['mode']}",
            flush=True,
        )
        client = copy.copy(a)
        client.background = trial["background"]
        client.g4c_stream = trial["g4c_stream"]
        # The client sends a single append. Only the decoder scheduler may divide it into steps.
        rows = await g2_client.benchmark(
            client, trial["mode"], folder, cache_salt=cache_salt(plan["nonce"], index), suffix=trial["suffix"]
        )
        # PR #19884 logs the first admission and the reuse. Continuations are observed by the worker.
        await launch_g22._collect(root, folder, rows)
        _save(a.out / "partial.json", dict(deployment=a.deployment, trials_completed=index + 1))


def _resident(a):
    plan = g4j_plan.plan(a, a.chunks)
    shapes = " ".join(f"{g4j_plan.SUFFIX}x{n}" for n in a.backgrounds)
    print(
        f"G4J {a.deployment}, {len(g4j_plan.trials(plan))} trials, suffix x decodes {shapes}, "
        f"append {a.chunks} x {g4j_plan.SUFFIX // a.chunks} tokens, native B1 and PCP C.",
        flush=True,
    )
    launch_g1.run_mode(
        a,
        "C",
        worker_cls="g4j_worker.G4JWorker",
        prepare=partial(_prepare, plan=plan),
        workload=_workload,
        shadow=lambda root, rows: None,
    )


def main(argv=None):
    args = launch_g1.parse(argv, description=__doc__, extend=_args)
    if args.seed != g4j_plan.SEED:
        raise SystemExit(f"G4J requires --seed {g4j_plan.SEED} to reuse the G4H inputs")
    if not args.dry_run:
        launch_g1.create_output(args)
    stage, completed = "runtime", []
    try:
        print(f"G4J engine: {g2_bootstrap.runtime_path()}")
        for name in DEPLOYMENTS:
            if args.only not in ("both", name):
                continue
            a = _deployment(args, name)
            if not args.dry_run:
                stage = f"{name}/preflight"
                a.out.mkdir()
                launch_g1.preflight(a)
            stage = f"{name}/resident"
            _resident(a)
            completed.append(name)
        if args.dry_run:
            return
        stage = "verify"
        import g4j_verify

        report = g4j_verify.verify(args.out)
        if report["status"] not in ("G4J_PASS", "G4J_REVIEW", "G4J_FAIL"):
            raise ValueError("Unexpected G4J verification result")
    except (Exception, SystemExit, KeyboardInterrupt) as exc:
        if args.dry_run:
            raise
        # Keep detailed failure text local. The compact summary can be shared without tokens or model paths.
        error = f"{type(exc).__name__}: {exc}".replace(str(args.model), "<model>")
        print(f"G4J {stage} failed: {error}", file=sys.stderr)
        report = dict(status="G4J_FAIL", stage=stage, completed=completed, error_type=type(exc).__name__)
        if "/" in stage:
            _save(
                a.out / "failure.json",
                dict(**report, error=error, diagnostics=launch_g22._diagnostics(a.out / "C", a.model)),
            )
    _save(args.out / "summary.json", report)
    print(f"{report['status']}  {args.out}/summary.json")
    if report["status"] != "G4J_PASS":
        raise SystemExit(1)
    (args.out / "SUCCESS").touch()


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    main()
