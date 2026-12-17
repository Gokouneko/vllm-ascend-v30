# SPDX-License-Identifier: Apache-2.0
"""Sweep append lengths and background stream counts on one resident P/D/H deployment."""

from __future__ import annotations

import argparse
import copy
import json
import signal
import sys
import uuid
from functools import partial
from itertools import groupby

import g2_bootstrap
import g2_client
import launch_g1
import launch_g22
from g3_plan import MAX_OUTPUT, MIN_OUTPUT, suite_trials
from g22_plan import cache_salt, trial_dir
from g31_plan import BACKGROUNDS, LENGTHS
from launch_g21 import _save


def _args(parser, *, g31):
    parser.set_defaults(g31=g31)

    def distinct(allowed):
        def parse(value):
            items = [int(n) for n in value.split(",")]
            if len(set(items)) != len(items) or any(n not in allowed for n in items):
                raise argparse.ArgumentTypeError(f"Use distinct values from {tuple(allowed)}")
            return items

        return parse

    def bg_output(value):
        if not MIN_OUTPUT <= int(value) <= MAX_OUTPUT:
            raise argparse.ArgumentTypeError(f"Use {MIN_OUTPUT}..{MAX_OUTPUT} generated background tokens")
        return int(value)

    parser.add_argument(
        "--lengths",
        type=distinct(LENGTHS if g31 else g2_client.SUFFIXES),
        default="2048,4096" if g31 else "1024,2048,4096",
        help="Comma-separated append sizes (default %(default)s)",
    )
    parser.add_argument(
        "--backgrounds",
        type=distinct(BACKGROUNDS if g31 else range(1, 17)),
        default="1,8" if g31 else "1,8,16",
        help="Comma-separated stream counts (default %(default)s)",
    )
    parser.add_argument("--pairs", type=int, choices=(2, 4), default=4, help="Measured pairs per cell")
    parser.add_argument("--bg-output", type=bg_output, default=128, help="Tokens per background stream")


def _plan(a):
    plan = dict(
        g3=True, model=str(a.model), port=a.link_port, lengths=a.lengths, backgrounds=a.backgrounds, pairs=a.pairs
    )
    if a.g31:
        plan["g31"] = True
    return plan


def _preview(a):
    sequence = suite_trials(_plan(a))
    count = len(a.lengths) * len(a.backgrounds)
    print(f"{'G3.1' if a.g31 else 'G3'} engine: {g2_bootstrap.runtime_path()}")
    cells = "1 cell" if count == 1 else f"{count} cells"
    print(f"{cells}, {len(sequence)} trials on one resident P/D/H deployment.")
    print(f"{a.pairs} measured pairs per cell, {a.bg_output} tokens per background stream.")
    if a.g31:
        print("Both layouts use PCP. C splits contiguous halves and Z pairs the head with the tail.")
    for cell, group in groupby(sequence, key=lambda t: t["cell"]):
        entries = list(group)
        first = entries[0]
        order = " ".join(t.get("layout", t["mode"]) for t in entries)
        print(f"Cell {cell}  suffix={first['suffix']}  background={first['background']}  {order}", flush=True)


def _prepare(a, mode, root):
    plan = dict(**_plan(a), nonce=uuid.uuid4().hex)
    for trial in suite_trials(plan):
        trial_dir(root, trial).mkdir(parents=True)
    _save(root / "g22.json", plan)


async def _workload(a, mode, root):
    if a.g31:
        from g31_verify import Audit
    else:
        from g3_verify import Audit

    plan = json.loads((root / "g22.json").read_text())
    sequence = suite_trials(plan)
    audit = Audit(a.out)
    for _, group in groupby(sequence, key=lambda t: t["cell"]):
        for trial in group:
            index = trial["index"]
            folder = trial_dir(root, trial)
            _save(root / "current.json", trial)
            phase = f"pair {trial['pair']}" if trial["pair"] else "warmup"
            label = f"layout={trial['layout']}" if a.g31 else trial["mode"]
            print(
                f"{'G3.1' if a.g31 else 'G3'} trial {index + 1}/{len(sequence)}  cell={trial['cell']}  "
                f"suffix={trial['suffix']}  background={trial['background']}  {phase}  {label}",
                flush=True,
            )
            args = copy.copy(a)
            args.background = trial["background"]
            rows = await g2_client.benchmark(
                args, trial["mode"], folder, cache_salt=cache_salt(plan["nonce"], index), suffix=trial["suffix"]
            )
            await launch_g22._collect(root, folder, rows)
            audit.add(trial)
        # A partial report always ends at a complete cell, including its two calibration trials.
        _save(a.out / "partial.json", audit.report())


def main(argv=None, *, g31=False, description=__doc__):
    a = launch_g1.parse(argv, description=description, extend=partial(_args, g31=g31))
    version = "G31" if g31 else "G3"
    if not a.dry_run:
        launch_g1.create_output(a)
    stage = "runtime"
    try:
        _preview(a)
        if not a.dry_run:
            stage = "preflight"
            launch_g1.preflight(a)
        stage = "resident"
        launch_g1.run_mode(
            a,
            "C",
            worker_cls="g22_worker.G22Worker",
            prepare=_prepare,
            workload=_workload,
            shadow=lambda root, rows: None,
        )
        if a.dry_run:
            return
        stage = "verify"
        if g31:
            from g31_verify import verify
        else:
            from g3_verify import verify

        report = verify(a.out)
        if report["status"] not in (f"{version}_PASS", f"{version}_REVIEW", f"{version}_FAIL"):
            raise ValueError(f"Unknown {version} status: {report['status']}")
    except (Exception, SystemExit, KeyboardInterrupt) as exc:
        if a.dry_run:
            raise
        error = f"{type(exc).__name__}: {exc}".replace(str(a.model), "<model>")
        report = dict(status=f"{version}_FAIL", stage=stage, error=error)
        print(error, file=sys.stderr)
    if report["status"] == f"{version}_FAIL":
        checkpoint = a.out / "partial.json"
        if checkpoint.is_file():
            report = {**json.loads(checkpoint.read_text()), **report}
        diagnostics = launch_g22._diagnostics(a.out / "C", a.model)
        index = diagnostics.get("current", {}).get("index")
        sequence = suite_trials(_plan(a))
        if type(index) is int and 0 <= index < len(sequence):
            diagnostics["planned"] = sequence[index]
        report["diagnostics"] = diagnostics
    _save(a.out / "report.json", report)
    print(f"{report['status']}  {a.out}/report.json")
    if report["status"] != f"{version}_PASS":
        raise SystemExit(1)
    (a.out / "SUCCESS").touch()


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    main()
