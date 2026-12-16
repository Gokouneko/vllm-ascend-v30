# SPDX-License-Identifier: Apache-2.0
"""Bracket three split append trials with two independent native decoder runs."""

from __future__ import annotations

import copy
import signal
import sys

import g2_bootstrap
import g2_client
import launch_g1
import launch_g2
from g21_runtime import mode_for


def _prepare(a, mode, folder):
    import run

    launch_g2._prepare(a, mode, folder)
    run.save(folder / "g21.json", dict(label=a.out.name))


def _save(path, report):
    """Keep the preceding checkpoint intact if interrupted while writing the next one."""
    import run

    tmp = path.with_suffix(".tmp")
    run.save(tmp, report)
    tmp.replace(path)


def _diagnostics(out, label):
    """Keep failure evidence keyed by trial without copying prompts or local model paths."""
    try:
        records = launch_g2._diagnostics(out / label).get(mode_for(label), {})
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
        return dict(error=f"Failed to recover diagnostics: {exc}")
    for record in records.values():
        if isinstance(record, dict):
            for key in ("model", "prompt_ids", "output_ids", "decode_ids", "top1"):
                record.pop(key, None)
    return records


def main(argv=None):
    a = launch_g1.parse(argv, description=__doc__, extend=launch_g2._workload_args)
    from g21_verify import LABELS, verify

    if not a.dry_run:
        launch_g1.create_output(a)
    stage = "runtime"
    report = {}
    try:
        print(f"G2.1 engine: {g2_bootstrap.runtime_path()}")
        print(f"{', '.join(LABELS)} with {a.background} background streams of {a.bg_output} tokens per trial.")
        if not a.dry_run:
            stage = "preflight"
            launch_g1.preflight(a)
        for index, label in enumerate(LABELS, 1):
            stage = label
            trial = copy.copy(a)
            trial.out = a.out / label
            if not a.dry_run:
                trial.out.mkdir()
            print(f"\nG2.1 trial {index}/{len(LABELS)}  {label}", flush=True)
            launch_g1.run_mode(
                trial,
                mode_for(label),
                worker_cls="g2_worker.G2Worker",
                prepare=_prepare,
                workload=g2_client.benchmark,
                shadow=launch_g1.collect_shadow,
            )
            if not a.dry_run:
                report = verify(a.out, completed=LABELS[:index])
                _save(a.out / "partial.json", report)
        if a.dry_run:
            return
        stage = "verify"
        report = verify(a.out)
        if report["status"] not in ("G21_PASS", "G21_REVIEW", "G21_FAIL"):
            raise ValueError(f"Unknown G2.1 status: {report['status']}")
    except (Exception, SystemExit, KeyboardInterrupt) as exc:
        if a.dry_run:
            raise
        report.update(status="G21_FAIL", stage=stage, error=f"{type(exc).__name__}: {exc}")
        print(report["error"], file=sys.stderr)
    if report["status"] == "G21_FAIL":
        failed = [label for label in LABELS if label == stage or label in report.get("errors", {})]
        report["diagnostics"] = {label: _diagnostics(a.out, label) for label in failed}
    _save(a.out / "report.json", report)
    print(f"{report['status']}  {a.out}/report.json")
    if report["status"] != "G21_PASS":
        raise SystemExit(1)
    (a.out / "SUCCESS").touch()


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    main()
