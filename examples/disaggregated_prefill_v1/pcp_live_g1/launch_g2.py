# SPDX-License-Identifier: Apache-2.0
"""Compare the original decoder with a warm two-device PCP append during background decoding."""

from __future__ import annotations

import argparse
import json
import signal
import sys

import g2_client
import launch_g1

MODES = ("B1", "C")


def _workload_args(parser):
    def bg_output(n):
        if not 64 <= int(n) <= 2048:
            raise argparse.ArgumentTypeError("Use 64..2048 generated background tokens")
        return int(n)

    parser.add_argument(
        "--background", type=int, choices=range(1, 17), default=8, help="Background streams (default 8)"
    )
    parser.add_argument("--bg-output", type=bg_output, default=512, help="Tokens per background stream (default 512)")


def _prepare(a, mode, folder):
    import run

    # Both workers can read this before prime. armed.json is published later at the injection barrier.
    run.save(folder / "g2.json", dict(mode=mode, port=a.link_port, model=str(a.model), background=a.background))


def _diagnostics(out):
    # A failed stream can leave useful scheduler evidence before the normal collector runs.
    for mode in MODES:
        folder = out / mode
        requests = folder / "requests.jsonl"
        if requests.is_file() and (folder / "decoder.log").is_file() and not (folder / "shadow.json").exists():
            try:
                rows = [json.loads(line) for line in requests.read_text().splitlines() if line.strip()]
                launch_g1.collect_shadow(folder, rows)
            except (OSError, ValueError, KeyError, TypeError) as exc:
                print(f"Unable to recover {mode} scheduler evidence: {exc}", file=sys.stderr)
    return launch_g1.diagnostics(out, MODES, extra=("g2", "warm", "warm_helper", "armed"))


def main(argv=None):
    a = launch_g1.parse(argv, description=__doc__, extend=_workload_args)
    import g2_bootstrap
    import run

    if not a.dry_run:
        launch_g1.create_output(a)
    stage = "runtime"
    try:
        runtime = g2_bootstrap.runtime_path()
        print(f"G2 engine: {runtime}")
        print(f"B1 then C with {a.background} background streams of {a.bg_output} tokens. Append after 32 tokens.")
        if not a.dry_run:
            stage = "preflight"
            launch_g1.preflight(a)
        for mode in MODES:
            stage = mode
            launch_g1.run_mode(
                a,
                mode,
                worker_cls="g2_worker.G2Worker",
                prepare=_prepare,
                workload=g2_client.benchmark,
                shadow=launch_g1.collect_shadow,
            )
        if a.dry_run:
            return
        stage = "verify"
        from g2_verify import verify

        report = verify(a.out)
        if report["status"] not in ("G2_PASS", "G2_REVIEW", "G2_FAIL"):
            raise ValueError(f"Unknown G2 status: {report['status']}")
    except (Exception, SystemExit) as exc:
        if a.dry_run:
            raise
        report = dict(status="G2_FAIL", stage=stage, error=f"{type(exc).__name__}: {exc}")
        print(report["error"], file=sys.stderr)
    if report["status"] == "G2_FAIL":
        report["diagnostics"] = _diagnostics(a.out)
    run.save(a.out / "report.json", report)
    print(f"{report['status']}  {a.out}/report.json")
    if report["status"] != "G2_PASS":
        raise SystemExit(1)
    (a.out / "SUCCESS").touch()


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    try:
        main()
    except KeyboardInterrupt:
        sys.exit(130)
