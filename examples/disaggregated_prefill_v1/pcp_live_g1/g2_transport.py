# SPDX-License-Identifier: Apache-2.0
"""Warm one immutable prefix before the background streams, then exchange only new K/V."""

from __future__ import annotations

import hashlib
import json
import time
from contextlib import contextmanager, nullcontext
from pathlib import Path

from g1_link import link
from g1_verify import digest, require
from g21_runtime import DEFERRED, HotTransfer, arm_label, wait_for_release


def wire(cfg):
    block = (cfg.shape(cfg.half), "bfloat16")
    return (
        [(0, cfg.shape(cfg.prefix), "bfloat16")] * cfg.layers
        + [(1, (1,), "int64"), (0, (cfg.half,), "int64")]
        + [(0, *block), (1, *block)] * cfg.layers
        + [(1, (1, cfg.hidden), "bfloat16")]
    )


def counters(channel, initial=None):
    initial = initial or {}
    return {k: (getattr(channel, k, 0) - initial.get(k, 0)) for k in ("tx_bytes", "rx_bytes", "calls", "exchange_ms")}


class WarmHistory:
    """Adapt the G1 helper to the warm protocol, retaining only H's own prefix between requests."""

    def __init__(self, transfer, prefixes, cfg, *, paired=False):
        self.transfer = transfer
        self.prefixes = prefixes
        self.cfg = cfg
        if paired:
            require(cfg.half % (2 * cfg.block) == 0, "Z quarters must be block-aligned")
        self.owner_before = cfg.half // 2 if paired else cfg.half
        self.start = cfg.prefix + self.owner_before
        self.index = 0

    def __call__(self, src, shape, payload=None):
        import torch

        if src == 1:
            return self.transfer(src, shape, payload)
        if self.index >= len(self.prefixes) or tuple(shape) != self.cfg.shape(self.start) or payload is not None:
            raise RuntimeError("Out-of-order warm history request")
        prefix = self.prefixes[self.index]
        self.index += 1
        # For Z, D also sends its last quarter. Those positions are in H's future.
        owner = self.transfer(0, self.cfg.shape(self.cfg.half))
        return torch.cat((prefix, owner[:, : self.owner_before]), dim=1)


def prefix_phases(timing):
    """Accumulate host elapsed time around existing owner operations without device fences."""
    if timing is None:
        return lambda _: nullcontext()
    timing.update(prefix_gather_ms=0.0, prefix_broadcast_ms=0.0, prefix_hash_ms=0.0, prefix_ack_ms=0.0)

    @contextmanager
    def measure(phase):
        start = time.monotonic_ns()
        yield
        timing[f"prefix_{phase}_ms"] += (time.monotonic_ns() - start) / 1e6

    return measure


def warm_owner(channel, layers, pages, cfg, *, timing=None):
    import torch
    from g1_split import gather

    measure = prefix_phases(timing)
    checksum = hashlib.sha256()
    for layer in layers:
        with measure("gather"):
            kv = gather(layer.kv_cache, pages)
        with measure("hash"):
            checksum.update(kv.cpu().view(torch.int16).numpy())
        if channel is not None:
            with measure("broadcast"):
                channel(0, cfg.shape(cfg.prefix), kv)
    if channel is not None:
        with measure("ack"):
            require(channel(1, (1,)).item() == 1, "No warm helper acknowledgement")
    return checksum.hexdigest()


def prepare_helper(worker, model, transfer, cfg, *, rehearse):
    """Receive and acknowledge the immutable prefix once per link."""
    import torch

    prefixes = []
    checksum = hashlib.sha256()
    for _ in range(cfg.layers):
        kv = transfer(0, cfg.shape(cfg.prefix))
        prefixes.append(kv)
        checksum.update(kv.cpu().view(torch.int16).numpy())
    rehearsal = {}
    if rehearse:
        from g21_rehearsal import rehearse as run_rehearsal

        rehearsal = run_rehearsal(worker, model, prefixes, cfg)
    transfer(1, (1,), torch.ones(1, dtype=torch.int64, device=prefixes[0].device))
    return prefixes, dict(**rehearsal, prefix_sha256=checksum.hexdigest())


def helper_append(worker, model, transfer, prefixes, cfg, entry, ids, *, history=None):
    """Evaluate a single suffix with fresh history cursors and the prepared prefix."""
    import torch
    from g1_split import helper_forward
    from vllm.config import set_current_vllm_config
    from vllm.forward_context import set_forward_context

    from vllm_ascend.ops.rotary_embedding import update_cos_sin

    token_hash = digest(ids.cpu().tolist())
    require(entry["suffix_ids_sha256"] == token_hash and entry["mode"] == "C", "H append IDs disagree")
    if history is None:
        history = WarmHistory(transfer, prefixes, cfg, paired=entry.get("layout") == "Z")
    positions = torch.arange(history.start, history.start + cfg.half, dtype=torch.int64, device=ids.device)
    with (
        set_current_vllm_config(worker.vllm_config),
        set_forward_context(None, worker.vllm_config, num_tokens=cfg.half),
    ):
        update_cos_sin(positions)
        last, counts = helper_forward(model, ids, positions, history, layout=cfg, history_length=history.start)
    require(history.index == cfg.layers, "Incomplete helper history")
    transfer(1, (1, cfg.hidden), last)
    return token_hash, counts


def run_helper(worker, request, port, worker_state):
    import torch
    from g1_helper import save
    from g1_split import G1

    folder = Path.cwd()
    label = arm_label(folder)
    require(label == request.get("g21_label"), "D and H were started for different experiments")
    details = {}
    state = worker_state(worker)
    model = worker.model_runner.get_model()
    start = time.monotonic_ns()
    with torch.inference_mode(), link(1, port, wire(G1)) as transfer:
        prefixes, warm = prepare_helper(worker, model, transfer, G1, rehearse=label == "C2")
        prepared = counters(transfer)
        save(
            folder / "warm_helper.json",
            dict(
                **state,
                **prepared,
                **warm,
                request=request["request"],
                warm_ms=(time.monotonic_ns() - start) / 1e6,
            ),
        )
        # Avoid parking an HCCL operation across unrelated background steps.
        deadline = time.monotonic() + 540
        while not (folder / "entry.json").is_file():
            if (folder / "skipped.json").is_file():
                raise RuntimeError("Mixed step rejected by D")
            if time.monotonic() >= deadline:
                raise TimeoutError("No mixed append admitted after warmup")
            time.sleep(0.001)
        if label:
            transfer = HotTransfer(transfer)
        ids = transfer(0, (G1.half,))
        begin = time.monotonic_ns()
        entry = json.loads((folder / "entry.json").read_text())
        token_hash, counts = helper_append(worker, model, transfer, prefixes, G1, entry, ids)
        forward_ms = (time.monotonic_ns() - begin) / 1e6
        hot = counters(transfer, prepared)
        if label:
            details.update(g21_label=label, broadcasts=transfer.trace, teardown_phase="mixed")
            if label in DEFERRED:
                reuse = wait_for_release(folder, label, entry["request"])
                details.update(release_request=reuse, teardown_phase="reuse")
            details["teardown_start_ns"] = time.monotonic_ns()
    if label:
        end = time.monotonic_ns()
        details.update(teardown_end_ns=end, teardown_ms=(end - details["teardown_start_ns"]) / 1e6)
    require(state == worker_state(worker), "Helper model or default group changed")
    return dict(
        **state,
        **hot,
        **details,
        request=entry["request"],
        prompt_sha256=entry["prompt_sha256"],
        token_sha256=token_hash,
        counts=counts,
        forward_ms=forward_ms,
    )
