# SPDX-License-Identifier: Apache-2.0
"""One logical 8192-token append per trial. Only the decoder scheduler divides the input."""

from g1_verify import require
from g5_sweeps import CHUNK_STEPS, chunk_stage
from g59_plan import check_retrieval
from g523_plan import sweep
from g524_plan import AUDITS, ORDERS, WARMUP, WIDTHS, phase_for

SUFFIX = 8192


def deployments(spec):
    stage = chunk_stage(spec)
    require(stage is not None and spec[stage] is True, "Missing decoder schedule comparison")
    return {"single": 1, "chunked": CHUNK_STEPS[stage]}


def threshold(chunks):
    return SUFFIX // chunks if chunks > 1 else 0


def sequence(spec):
    schedules = deployments(spec)
    check_retrieval(spec, chunk_stage(spec))
    chunks = spec.get("chunks")
    require(
        type(chunks) is int
        and chunks in schedules.values()
        and type(spec.get("long_prefill_token_threshold")) is int
        and spec["long_prefill_token_threshold"] == threshold(chunks),
        "Unexpected number of steps or step length for this 8192-token append",
    )
    jobs = sweep(
        spec,
        length_orders=((SUFFIX,),) * 6,
        widths=WIDTHS,
        audits=AUDITS,
        warmup=WARMUP,
        orders=ORDERS,
        phase_for=phase_for,
    )
    return [dict(trial, chunks=chunks) for trial in jobs]


def step_folders(folder, trial):
    if trial["chunks"] == 1:
        return [folder]
    return [folder / f"chunk-{j}" for j in range(trial["chunks"])]
