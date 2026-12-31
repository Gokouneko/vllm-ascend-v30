# SPDX-License-Identifier: Apache-2.0
"""Run successive G5.36 deployments or the G5.37 through G5.40 experiments."""

import copy
import uuid

import launch_g1
from g1_verify import require
from g5_plan import save
from g5_sweeps import owner_sequences
from g518_results import result_files
from g536_config import capture_sizes, four_streams_only, record_owner_capacity


def compare(args, deploy):
    smoke = getattr(args, "g535_smoke", False)
    label = "G536_SMOKE" if smoke else "G536"
    order = ["graph", "eager"] if getattr(args, "graph_first", False) else ["eager", "graph"]
    frequency = getattr(args, "g537_frequency", False)
    sweep = getattr(args, "g538_sweep", False)
    chunked = getattr(args, "g539_chunked", False)
    loaded = getattr(args, "g540_load", False)
    if chunked:
        from g5_plan import trials
        from g539_plan import deployments

        label = "G539_SMOKE" if smoke else "G539"
        planned = dict(deployments(args))
        order = list(planned)
        total = sum(len(trials(vars(a))) for a in planned.values())
    elif frequency or sweep:
        from g5_plan import trials

        label = ("G540" if loaded else "G538" if sweep else "G537") + ("_SMOKE" if smoke else "")
        order, total = ["graph"], len(trials(vars(args)))
    else:
        total = 24 if smoke else 370
    sizes = capture_sizes(four_streams_only(vars(args)), getattr(args, "owner_loads", None))
    print(f"{label} order={','.join(order)} total_trials={total} decode_sizes={sizes}")
    if getattr(args, "g536_low_memory", False):
        m = args.g536_memory
        if loaded and record_owner_capacity(vars(args)):
            print(
                f"Owner: max_num_seqs={owner_sequences(args.owner_loads)} D_budget={args.budget} "
                f"owner_KV_MiB={m['owner_blocks'] * m['block_bytes'] // (1 << 20)}"
            )
        print(
            f"Low memory: owners={m['owners']} owner_blocks={m['owner_blocks']} helper_blocks={m['helper_blocks']} "
            f"block_bytes={m['block_bytes']} D_HCCL_BUFFSIZE={m['hccl_mb']} audit_reference=cpu"
        )
    if not args.dry_run:
        launch_g1.create_output(args)
    completed = []
    try:
        for stage in order:
            if chunked:
                a = planned[stage]
            else:
                a = copy.copy(args)
                a.out = args.out / stage
                a.deployment_order = order
                a.g536_mode = stage
                a.nonce = uuid.uuid4().hex
            require(deploy(a) == 0, f"Failed {stage} deployment")
            completed.append(stage)
        if args.dry_run:
            return 0
        stage = "verify"
        if chunked:
            from g539_verify import verify
        elif loaded:
            from g540_verify import verify
        elif sweep:
            from g538_verify import verify
        elif frequency:
            from g537_verify import verify
        else:
            from g536_verify import verify

        report = verify(args.out)
        save(args.out / "summary.json", report, compact=True)
    except (Exception, SystemExit, KeyboardInterrupt) as exc:
        if not args.dry_run:
            failure = dict(status=f"{label}_FAIL", stage=stage, completed=completed, error_type=type(exc).__name__)
            if getattr(args, "g536_low_memory", False):
                failure["memory"] = args.g536_memory
            if stage in order:
                from g536_failure import failure_context

                failure["diagnostics"] = failure_context(args.out / stage, args.devices, args.p_device)
            save(args.out / "summary.json", failure)
            save(args.out / "failure.json", dict(**failure, error=str(exc)))
        raise
    if sweep:
        if chunked:
            from g539_stats import table
        elif loaded:
            from g540_stats import table
        else:
            from g538_stats import table

        print(table(report))
    for path in result_files(args.out, stage=label.lower()):
        print(path)
    print(report["status"], args.out / "summary.json")
    return 1  # Diagnostic REVIEW is not a performance or accuracy pass.
