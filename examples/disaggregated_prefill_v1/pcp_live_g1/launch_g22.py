# SPDX-License-Identifier: Apache-2.0
"""Measure order-balanced native and split appends on one resident P/D/H deployment."""

from __future__ import annotations

import argparse
import asyncio
import json
import signal
import sys
import time
import uuid

import g2_bootstrap
import g2_client
import launch_g1
from g22_plan import cache_salt, trial_dir, trials
from launch_g21 import _save


def _args(parser):
    def bg_output(n):
        if not 64 <= int(n) <= 1024:
            raise argparse.ArgumentTypeError("Use 64..1024 generated background tokens")
        return int(n)

    parser.add_argument("--pairs", type=int, choices=(2, 4, 6, 8), default=4, help="Measured pairs after warmup")
    parser.add_argument("--background", type=int, choices=range(1, 17), default=8, help="Background streams")
    parser.add_argument("--bg-output", type=bg_output, default=512, help="Tokens per background stream")


def _prepare(a, mode, root):
    for trial in trials(a.pairs):
        trial_dir(root, trial).mkdir(parents=True)
    _save(
        root / "g22.json",
        dict(model=str(a.model), port=a.link_port, background=a.background, pairs=a.pairs, nonce=uuid.uuid4().hex),
    )


async def _collect(root, folder, rows, *, timeout=10):
    """Wait for each endpoint's evidence and isolate just this trial's two scheduler records."""
    from report import read_shadow

    expected = ["worker.json"]
    if folder.name == "C":
        expected.append("helper.json")
    deadline = time.monotonic() + timeout
    while True:
        missing = [name for name in expected if not (folder / name).is_file()]
        if (root / "skipped.json").is_file():
            raise RuntimeError("Decoder aborted the active trial")
        if not missing:
            if folder.name == "AUTO" and len(expected) == 1:
                worker = json.loads((folder / "worker.json").read_text())
                if worker["mode"] == "C":
                    expected.append("helper.json")
                    continue
            shadow = read_shadow(root / "decoder.log", rows)
            if len(shadow) == 2:
                _save(folder / "shadow.json", shadow)
                return
            missing.append("two scheduler observations")
        if time.monotonic() >= deadline:
            raise TimeoutError(f"{folder.relative_to(root)} missing {', '.join(missing)}")
        await asyncio.sleep(0.05)


async def _workload(a, mode, root):
    from g22_verify import verify

    plan = json.loads((root / "g22.json").read_text())
    sequence = trials(plan["pairs"])
    for trial in sequence:
        index = trial["index"]
        folder = trial_dir(root, trial)
        _save(root / "current.json", trial)
        phase = f"pair {trial['pair']}" if trial["pair"] else "warmup"
        print(f"G2.2 trial {index + 1}/{len(sequence)}  {phase}  {trial['mode']}", flush=True)
        salt = cache_salt(plan["nonce"], index)
        rows = await g2_client.benchmark(a, trial["mode"], folder, cache_salt=salt)
        await _collect(root, folder, rows)
        progress = verify(a.out, completed=index + 1)
        _save(a.out / "partial.json", progress)
        if progress["status"] == "G22_FAIL":
            raise RuntimeError(f"Trial {index} failed verification. See partial.json")


def _diagnostics(root, model):
    """Only export known diagnostic fields, leaving token arrays and model paths on the host."""
    records = {}
    for name, fields in (
        ("current", ("index", "mode", "pair")),
        ("skipped", ("error", "stage", "trial_index", "scheduled")),
    ):
        path = root / f"{name}.json"
        if path.is_file():
            try:
                raw = json.loads(path.read_text())
                records[name] = {k: raw[k] for k in fields if k in raw}
                if "error" in records[name]:
                    records[name]["error"] = str(raw["error"]).replace(str(model), "<model>")
            except (OSError, ValueError, TypeError) as exc:
                records[name] = dict(error=str(exc))
    return records


def main(argv=None):
    a = launch_g1.parse(argv, description=__doc__, extend=_args)
    if not a.dry_run:
        launch_g1.create_output(a)
    stage = "runtime"
    try:
        print(f"G2.2 engine: {g2_bootstrap.runtime_path()}")
        print(f"One resident P/D/H deployment with {a.background} background streams of {a.bg_output} tokens.")
        order = " ".join(t["mode"] for t in trials(a.pairs) if t["pair"])
        print(f"Warmup C B1, then {a.pairs} measured pairs: {order}", flush=True)
        if not a.dry_run:
            stage = "preflight"
            launch_g1.preflight(a)
        stage = "resident"
        # Each trial collects shadow observations before switching the active directory.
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
        from g22_verify import verify

        report = verify(a.out)
        if report["status"] not in ("G22_PASS", "G22_REVIEW", "G22_FAIL"):
            raise ValueError(f"Unknown G2.2 status: {report['status']}")
    except (Exception, SystemExit, KeyboardInterrupt) as exc:
        if a.dry_run:
            raise
        partial = a.out / "partial.json"
        report = json.loads(partial.read_text()) if partial.is_file() else {}
        error = f"{type(exc).__name__}: {exc}".replace(str(a.model), "<model>")
        report.update(status="G22_FAIL", stage=stage, error=error)
        print(report["error"], file=sys.stderr)
    if report["status"] == "G22_FAIL":
        report["diagnostics"] = _diagnostics(a.out / "C", a.model)
    _save(a.out / "report.json", report)
    print(f"{report['status']}  {a.out}/report.json")
    if report["status"] != "G22_PASS":
        raise SystemExit(1)
    (a.out / "SUCCESS").touch()


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    main()
