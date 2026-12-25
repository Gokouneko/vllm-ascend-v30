# SPDX-License-Identifier: Apache-2.0
"""One logical 8192-token append per trial. Only the decoder scheduler divides the input."""

from g1_verify import require
from g59_plan import check_retrieval
from g523_plan import sweep
from g524_plan import AUDITS, ORDERS, WARMUP, WIDTHS, phase_for

DEPLOYMENTS = {"single": 1, "chunked": 4}
SUFFIX = 8192


def sequence(spec):
    check_retrieval(spec, "g526")
    chunks = spec.get("chunks")
    require(
        type(chunks) is int
        and chunks in DEPLOYMENTS.values()
        and spec.get("long_prefill_token_threshold") == (2048 if chunks == 4 else 0),
        "G5.26 requires one full append or four 2048-token steps",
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
