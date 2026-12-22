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


def _args(parser, *, experiment):
    g31 = experiment == "G3.1"
    if experiment in ("G4", "G4R", "G4A", "G4B", "G4C", "G4D", "G4E", "G4F", "G4G", "G4H", "G4I"):
        if experiment == "G4I":
            import g4i_plan as sweep
        elif experiment == "G4H":
            import g4h_plan as sweep
        elif experiment == "G4G":
            import g4g_plan as sweep
        elif experiment == "G4F":
            import g4f_plan as sweep
        elif experiment == "G4C":
            import g4c_plan as sweep
        else:
            import g4_plan as sweep

        pairs = sweep.PAIRS
        if experiment in ("G4F", "G4G", "G4H", "G4I"):
            parser.set_defaults(accuracy_only=False)
        if experiment in ("G4A", "G4B"):
            from g4a_plan import GROUPS

            pairs = GROUPS
            parser.set_defaults(accuracy_only=True)
        if experiment in ("G4D", "G4E"):
            if experiment == "G4D":
                from g4d_plan import GROUPS
            else:
                from g4e_plan import GROUPS

            pairs = GROUPS
            parser.set_defaults(accuracy_only=True)
        if experiment == "G4R":
            parser.add_argument(
                "--accuracy-only",
                action="store_true",
                help="Run only 14 native/PCP pairs, including direct append KV checks. No timing or AUTO.",
            )
        parser.set_defaults(
            experiment=experiment,
            g31=False,
            g32=False,
            g33=False,
            g34=False,
            g4=True,
            lengths=list(sweep.LENGTHS),
            backgrounds=list(sweep.BACKGROUNDS),
            pairs=pairs,
            bg_output=128,
        )
        return
    parser.set_defaults(
        experiment=experiment,
        g31=g31,
        g32=experiment == "G3.2",
        g33=experiment == "G3.3",
        g34=experiment == "G3.4",
        g4=False,
    )
    if experiment in ("G3.2", "G3.3", "G3.4"):
        parser.set_defaults(lengths=[4096], backgrounds=[16], pairs=6 if experiment == "G3.2" else 8, bg_output=128)
        return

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
    if a.experiment != "G3":
        plan[a.experiment.lower().replace(".", "")] = True
    if a.experiment in ("G4R", "G4A", "G4B", "G4D", "G4E") and a.accuracy_only:
        plan["accuracy_only"] = True
    if a.experiment in ("G4C", "G4D", "G4E", "G4F", "G4G", "G4H", "G4I"):
        from g4c_plan import layouts

        plan["frozen_rows"] = layouts()
    if a.experiment in ("G4F", "G4G", "G4H", "G4I"):
        import g4f_plan

        plan["e_layouts"] = g4f_plan.layouts()
    return plan


def _label(t):
    return next(t[key] for key in ("g34_label", "g33_label", "g32_label", "layout", "mode") if key in t)


def _preview(a):
    sequence = suite_trials(_plan(a))
    count = len({t["cell"] for t in sequence})
    print(f"{a.experiment} engine: {g2_bootstrap.runtime_path()}")
    cells = "1 cell" if count == 1 else f"{count} cells"
    print(f"{cells}, {len(sequence)} trials on one resident P/D/H deployment.")
    if a.g4:
        if a.experiment == "G4I":
            print("G4H input 2, native B1/R and forced PCP E. Inject after all streams have received 33 tokens.")
        elif a.experiment == "G4H":
            print("Native B1/R, forced PCP E and live admission A. One warmup and 16 balanced groups per shape.")
        elif a.experiment == "G4G":
            print("Timing only. B1, native repeat R and E. One warmup and 24 balanced triples per shape.")
        elif a.experiment == "G4F":
            print("Timing only. B1, native repeat R, L, E, H0 and U. One warmup and eight timed groups per shape.")
        elif a.experiment == "G4E":
            print("Scan gate_up and down on the first L. Compare B1/L/E on two inputs. No timing or AUTO.")
        elif a.experiment == "G4D":
            print("Accuracy only. B1/L/H0/U on two inputs with two visits each. No timing or AUTO.")
        elif a.experiment == "G4C":
            print("Frozen B1/L controls on two fresh inputs. Each shape has 4 trace, 1 warmup and 8 timed pairs.")
        elif a.experiment == "G4B":
            print("Accuracy only: F/B1/L then L/B1/F. Search once per shape on the first F split. No AUTO.")
        elif a.experiment == "G4A":
            print("Accuracy only: two groups per shape, B1/R/F and an extra Q for suffix 2048. No calibration or AUTO.")
        elif a.experiment == "G4R" and a.accuracy_only:
            print("Accuracy only: 14 B1/PCP pairs with append KV checks. No calibration or AUTO.")
        elif a.experiment == "G4R":
            print("4096x16 has 4 trace, 16 calibration and 16 validation pairs. Other cells use 2, 4 and 4.")
        else:
            print("2 trace and 4 calibration pairs per cell, then 4 fresh B1/AUTO pairs. No preset AUTO routes.")
        shapes = {t["cell"]: (t["suffix"], t["background"]) for t in sequence}
        print("Suffix x decodes:", " ".join(f"{s}x{n}" for s, n in shapes.values()))
        return
    groups = "four-arm groups" if a.g33 else "triples" if a.g32 else "pairs"
    if a.g34:
        print("4 diagnostic groups then 8 timing groups, each phase with its own warmup. B1, M, S, D16.")
    else:
        print(f"{a.pairs} measured {groups} per cell, {a.bg_output} tokens per background stream.")
    if a.g32:
        print("Accuracy only. B1 is native, C uses PCP, O adds D o_proj padding to C.")
    if a.g33:
        print("Accuracy only. D MLP rows: B1=4112, C=2064, M=4112 padded, S=1040+1024 split.")
    if a.g31:
        print("Both layouts use PCP. C splits contiguous halves and Z pairs the head with the tail.")
    for cell, group in groupby(sequence, key=lambda t: t["cell"]):
        entries = list(group)
        first = entries[0]
        order = " ".join(_label(t) for t in entries)
        name = first.get("phase", f"Cell {cell}")
        print(f"{name}  suffix={first['suffix']}  background={first['background']}  {order}", flush=True)


def _prepare(a, mode, root):
    plan = dict(**_plan(a), nonce=uuid.uuid4().hex)
    for trial in suite_trials(plan):
        trial_dir(root, trial).mkdir(parents=True)
    _save(root / "g22.json", plan)


def _verifier(a):
    if a.experiment == "G4I":
        import g4i_verify as verifier
    elif a.experiment == "G4H":
        import g4h_verify as verifier
    elif a.experiment == "G4G":
        import g4g_verify as verifier
    elif a.experiment == "G4F":
        import g4f_verify as verifier
    elif a.experiment == "G4E":
        import g4e_verify as verifier
    elif a.experiment == "G4D":
        import g4d_verify as verifier
    elif a.experiment == "G4C":
        import g4c_verify as verifier
    elif a.experiment == "G4B":
        import g4b_verify as verifier
    elif a.experiment == "G4A":
        import g4a_verify as verifier
    elif a.experiment == "G4R":
        import g4r_verify as verifier
    elif a.g4:
        import g4_verify as verifier
    elif a.g34:
        import g34_verify as verifier
    elif a.g33:
        import g33_verify as verifier
    elif a.g32:
        import g32_verify as verifier
    elif a.g31:
        import g31_verify as verifier
    else:
        import g3_verify as verifier
    return verifier


async def _workload(a, mode, root):
    plan = json.loads((root / "g22.json").read_text())
    sequence = suite_trials(plan)
    audit = _verifier(a).Audit(a.out)
    for _, group in groupby(sequence, key=lambda t: t["cell"]):
        for trial in group:
            index = trial["index"]
            folder = trial_dir(root, trial)
            _save(root / "current.json", trial)
            unit = (
                "group"
                if a.g33 or a.g34 or a.experiment in ("G4A", "G4B", "G4D", "G4E", "G4F", "G4G", "G4H", "G4I")
                else "triple"
                if a.g32
                else "pair"
            )
            phase = f"{unit} {trial['pair']}" if trial["pair"] else "warmup"
            if a.g34 or a.g4:
                phase = f"{trial['phase']} {phase}"
            label = f"layout={trial['layout']}" if a.g31 else _label(trial)
            if "g4c_stream" in trial:
                label += f"  input={trial['g4c_stream']}"
            elif "g4_candidate" in trial:
                label += f"  candidate={trial['g4_candidate']}"
            if "append_arm" in trial:
                label += f"  arm={trial.get('g4f_arm', trial['append_arm'])}"
            print(
                f"{a.experiment} trial {index + 1}/{len(sequence)}  cell={trial['cell']}  "
                f"suffix={trial['suffix']}  background={trial['background']}  {phase}  {label}",
                flush=True,
            )
            args = copy.copy(a)
            args.background = trial["background"]
            if "g4c_stream" in trial:
                args.g4c_stream = trial["g4c_stream"]
            rows = await g2_client.benchmark(
                args, trial["mode"], folder, cache_salt=cache_salt(plan["nonce"], index), suffix=trial["suffix"]
            )
            await launch_g22._collect(root, folder, rows)
            audit.add(trial)
            if a.g4 and trial["phase"] == "calibration" and audit.profile is not None:
                _save(root / "profile.json", audit.profile)
                print(f"{a.experiment} calibration frozen. Validation will use only the earlier pairs.", flush=True)
            if trial["mode"] == "AUTO":
                worker = audit.arms[-1]["worker"]
                if a.experiment in ("G4H", "G4I"):
                    print(
                        f"{trial['g4f_arm']} selected {worker['mode']}  reason={worker['decision']['reason']}",
                        flush=True,
                    )
                else:
                    print(f"AUTO selected {worker['g4_label']}  reason={worker['decision']['reason']}", flush=True)
            if (a.g32 or a.g33 or a.g34) and (index + 1) % audit.arms_per_group == 0 and index + 1 < len(sequence):
                _save(a.out / "partial.json", audit.report())
        # The regular sweeps checkpoint at cell boundaries.
        _save(a.out / "partial.json", audit.report())


def main(argv=None, *, g31=False, g32=False, g33=False, experiment="G3", description=__doc__):
    experiment = "G3.3" if g33 else "G3.2" if g32 else "G3.1" if g31 else experiment
    a = launch_g1.parse(argv, description=description, extend=partial(_args, experiment=experiment))
    if a.experiment == "G4I":
        from g4i_plan import SEED

        if a.seed != SEED:
            raise SystemExit(f"G4I reuses G4H input 2 and requires --seed {SEED}")
    version = a.experiment.replace(".", "")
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
        report = _verifier(a).verify(a.out)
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
    if a.experiment in ("G4B", "G4C", "G4D", "G4E", "G4F", "G4G", "G4H", "G4I"):
        if a.experiment in ("G4F", "G4G", "G4H", "G4I"):
            compact = _verifier(a).compact
        elif a.experiment in ("G4D", "G4E"):
            from g4d_verify import compact
        elif a.experiment == "G4C":
            from g4c_verify import compact
        else:
            from g4b_summary import compact

        tmp = a.out / "summary.tmp"
        tmp.write_text(json.dumps(compact(report), ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n")
        tmp.replace(a.out / "summary.json")
        print(f"{version} compact results: {a.out}/summary.json")
    if report["status"] != f"{version}_PASS":
        raise SystemExit(1)
    (a.out / "SUCCESS").touch()


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    main()
