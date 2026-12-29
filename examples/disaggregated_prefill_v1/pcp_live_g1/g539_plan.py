# SPDX-License-Identifier: Apache-2.0
"""One 8192-token request per trial. Only D-side scheduler allocations vary."""

import copy
import uuid

import g538_plan
from g1_verify import require
from g524_plan import phase_for
from g526_plan import SUFFIX, threshold


def order_for(schedules, with_eager):
    require(
        type(with_eager) is bool
        and isinstance(schedules, list)
        and all(type(n) is int and n in (1, 2, 4) for n in schedules)
        and 1 in schedules
        and len(set(schedules)) == len(schedules) >= 2,
        "G5.39 --schedules needs 1 and at least one of 2 or 4, once each",
    )
    modes = ["graph", "eager"] if with_eager else ["graph"]
    return [f"{mode}-{n}" for mode in modes for n in schedules]


def deployments(args):
    """Prepare fresh service directories and cache salts without changing the trial inputs."""
    order = order_for(args.schedules, args.with_eager)
    result = []
    for name in order:
        a = copy.copy(args)
        a.g536_mode, count = name.split("-")
        a.chunks = int(count)
        a.long_prefill_token_threshold = threshold(a.chunks)
        a.deployment_order = order
        a.nonce = uuid.uuid4().hex
        a.out = args.out / name
        result.append((name, a))
    return result


def sequence(spec):
    order = order_for(spec["schedules"], spec["with_eager"])
    chunks = spec["chunks"]
    four_streams = spec.get("g539_four_streams", False)
    require(
        spec.get("g539_chunked") is True
        and type(four_streams) is bool
        and not (four_streams and spec.get("g535_smoke"))
        and spec["lengths"] == [SUFFIX]
        and spec["deployment_order"] == order
        and type(chunks) is int
        and f"{spec['g536_mode']}-{chunks}" in order
        and type(spec["long_prefill_token_threshold"]) is int
        and spec["long_prefill_token_threshold"] == threshold(chunks),
        "Inconsistent G5.39 decoder schedule or execution mode",
    )
    return [
        dict(t, g539_chunked=True, chunks=chunks, prefix_phase=phase_for(t["slot"])) for t in g538_plan.sequence(spec)
    ]
