# SPDX-License-Identifier: Apache-2.0
"""One local helper rehearsal before acknowledging the warm prefix in G2.1 C2."""

from __future__ import annotations

import time

from g1_verify import require


def rehearse(worker, model, prefixes, cfg):
    """Exercise the real H forward with fixed IDs and a zero D half, discarding all outputs."""
    import torch
    from g1_split import helper_forward
    from g2_transport import WarmHistory
    from vllm.config import set_current_vllm_config
    from vllm.forward_context import set_forward_context

    from vllm_ascend.ops.rotary_embedding import update_cos_sin

    require(len(prefixes) == cfg.layers > 0, "Missing rehearsal prefix layers")
    device = prefixes[0].device
    require(
        all(p.shape == cfg.shape(cfg.prefix) and p.dtype == torch.bfloat16 and p.device == device for p in prefixes),
        "Invalid rehearsal prefix layout",
    )
    if device.type == "npu":
        torch.npu.synchronize(device)
    start = time.monotonic_ns()
    ids = torch.full((cfg.half,), 1000, dtype=torch.int64, device=device)
    positions = torch.arange(cfg.middle, cfg.end, dtype=torch.int64, device=device)
    zeros = torch.zeros(cfg.shape(cfg.half), dtype=torch.bfloat16, device=device)
    calls = 0

    def local(src, shape, payload=None):
        nonlocal calls
        require(src == calls % 2 and tuple(shape) == zeros.shape, "Unexpected rehearsal KV exchange")
        calls += 1
        if src == 0:
            require(payload is None, "Unexpected D rehearsal payload")
            return zeros
        require(
            payload is not None
            and payload.shape == zeros.shape
            and payload.dtype == zeros.dtype
            and payload.device == device,
            "Invalid H rehearsal payload",
        )

    history = WarmHistory(local, prefixes, cfg)
    with (
        torch.inference_mode(),
        set_current_vllm_config(worker.vllm_config),
        set_forward_context(None, worker.vllm_config, num_tokens=cfg.half),
    ):
        update_cos_sin(positions)
        last, counts = helper_forward(model, ids, positions, history, layout=cfg)
    require(
        history.index == cfg.layers and calls == 2 * cfg.layers and counts == [cfg.half] * cfg.layers,
        "Incomplete rehearsal",
    )
    require(bool(torch.isfinite(last).all().cpu()), "Nonfinite H rehearsal result")
    if device.type == "npu":
        torch.npu.synchronize(device)
    return dict(rehearsal_ms=(time.monotonic_ns() - start) / 1e6, rehearsal_counts=counts)
