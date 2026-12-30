# SPDX-License-Identifier: Apache-2.0
"""Measure steady decoder batches at the MRv2 worker boundary on a single D."""

import json
import os
import time
from pathlib import Path

import torch
from g1_verify import digest, require
from g1_worker import prefill_tokens, save
from g536_config import BLOCK_BYTES
from g536_worker import _Dispatch, _exact
from g541_plan import MAX_SEQS, OUTPUT, PROMPT, decoder_limits
from g541_receipt import STEPS, prompt_hashes, validate_receipt

from vllm_ascend.worker.worker import NPUWorker


def _memory_snapshot():
    # Query only after the last measured clock. Device free bytes include other processes,
    # while the allocator peak belongs to this worker and spans the deployment.
    free, total = torch.npu.mem_get_info()
    return dict(free_bytes=free, total_bytes=total, peak_allocated_bytes=torch.npu.max_memory_allocated())


def _runtime(worker, spec):
    cfg = worker.vllm_config
    limits = decoder_limits(spec["loads"])
    manager = worker.model_runner.cudagraph_manager
    graph = spec["mode"] == "graph"
    captured = sorted(d.num_tokens for d in manager.graphs if _exact(d, d.num_tokens))
    require(
        spec["mode"] in ("graph", "eager")
        and cfg.parallel_config.tensor_parallel_size == cfg.parallel_config.data_parallel_size == 1
        and cfg.model_config.enforce_eager is (not graph)
        and cfg.compilation_config.mode == 0
        and manager.cudagraph_mode.name == ("FULL_DECODE_ONLY" if graph else "NONE")
        and captured == (spec["loads"] if graph else [])
        and len(captured) == len(manager.graphs),
        f"G5.41 expected uncompiled TP/DP=1 and the planned execution mode, captured {captured}",
    )
    require(
        os.environ.get("ASCEND_RT_VISIBLE_DEVICES") == str(spec["d_device"])
        and os.environ.get("HCCL_BUFFSIZE") == str(spec["hccl_mb"])
        and cfg.cache_config.kv_cache_memory_bytes == spec["kv_blocks"] * BLOCK_BYTES
        and cfg.cache_config.block_size == 128
        and cfg.scheduler_config.async_scheduling is False
        and cfg.scheduler_config.max_num_seqs == limits.max_seqs
        and cfg.scheduler_config.max_num_batched_tokens == limits.budget
        and spec["kv_blocks"] == limits.kv_blocks
        and cfg.speculative_config is None,
        "Unexpected G5.41 device, KV budget or decoder scheduling",
    )
    return dict(
        mode=spec["mode"],
        device=spec["d_device"],
        captured=captured,
        kv_blocks=spec["kv_blocks"],
        hccl_mb=spec["hccl_mb"],
        **(dict(max_num_seqs=limits.max_seqs, budget=limits.budget) if limits.max_seqs > MAX_SEQS else {}),
    )


class _Window:
    """Bind staggered admissions by prompt, then require one uninterrupted full batch."""

    def __init__(self, trial, runtime, started, timeout):
        self.trial = trial
        self.deadline = started + timeout * 10**9
        prompts = prompt_hashes(trial)
        self.slots = {key: i for i, key in enumerate(prompts)}
        self.ids = [None] * trial["load"]
        self.record = dict(**runtime, trial=trial, prompts=prompts, ids=self.ids, times_ns=[], positions=[], replays=[])
        self.done = False

    def observe(self, output, now):
        if self.done:
            return False
        require(now <= self.deadline, "G5.41 decode window timed out")
        cached, sizes = output.scheduled_cached_reqs, output.num_scheduled_tokens
        ended = getattr(output, "finished_req_ids", None) or ()
        require(
            not any(r in ended for r in self.ids)
            and not getattr(output, "preempted_req_ids", None)
            and not getattr(cached, "resumed_req_ids", None)
            and not getattr(output, "scheduled_spec_decode_tokens", None),
            "G5.41 request ended early, resumed or was preempted",
        )
        for req in output.scheduled_new_reqs:
            tokens = prefill_tokens(req)
            slot = self.slots.get(digest(list(tokens))) if tokens is not None else None
            require(
                slot is not None and self.ids[slot] is None and req.req_id not in self.ids,
                "Unknown or duplicate G5.41 prompt or request",
            )
            self.ids[slot] = req.req_id
        if output.scheduled_new_reqs or None in self.ids:
            return False
        load = len(self.ids)
        if not self.record["times_ns"] and (
            len(sizes) != load
            or any(n != 1 for n in sizes.values())
            or any(p < PROMPT for p in cached.num_computed_tokens)
        ):
            # A transferred request can already be bound while waiting for KV,
            # or consuming the final prompt token on its first local step.
            return False
        require(
            output.total_num_scheduled_tokens == load
            and sizes == dict.fromkeys(self.ids, 1)
            and len(cached.req_ids) == len(cached.num_computed_tokens) == load
            and set(cached.req_ids) == set(sizes),
            "G5.41 expected every resident request to decode one token",
        )
        # These positions come from CPU scheduling metadata. No device reads or barriers.
        positions = dict(zip(cached.req_ids, cached.num_computed_tokens))
        self.record["positions"].append([positions[r] for r in self.ids])
        self.record["times_ns"].append(now)
        return True


class G541Worker(NPUWorker):
    """Observe pure Decode. Admissions and tails use eager execution in both modes."""

    _window = None
    _pending = False

    def _flush(self):
        window = self._window
        require(json.loads(self._marker.read_text()) == window.trial, "G5.41 trial changed during sampling")
        if "max_num_seqs" in window.record:
            window.record["npu_memory"] = _memory_snapshot()
        validate_receipt(window.record, self._spec, window.trial)
        save(self._receipt, window.record)
        self._pending = False

    def _admit(self, now):
        root = Path.cwd().parent
        marker = root / "current.json"
        if not marker.exists():
            require(self._window is None, "G5.41 trial marker missing")
            return
        trial = json.loads(marker.read_text())
        if self._window is None:
            self._spec = json.loads((root / "plan.json").read_text())
            self._runtime_info = _runtime(self, self._spec)
        elif trial == self._window.trial:
            require(not self._window.done, "Unexpected G5.41 admission after sampling")
            return
        else:
            require(
                self._window.done and trial["index"] == self._window.trial["index"] + 1,
                "Incomplete or overlapping G5.41 trials",
            )
        self._window = _Window(trial, self._runtime_info, now, self._spec.get("timeout", 300))
        self._marker = marker
        self._receipt = root / f"{trial['index']:03d}" / "worker.json"
        require(not self._receipt.exists(), "G5.41 worker receipt already exists")

    def execute_model(self, scheduler_output, *args, **kwargs):
        now = time.monotonic_ns()
        call = super().execute_model
        if self._pending:
            self._flush()
        if scheduler_output.scheduled_new_reqs:
            self._admit(now)
        window = self._window
        if window is None:
            return call(scheduler_output, *args, **kwargs)
        full = window.observe(scheduler_output, now)
        tokens = scheduler_output.total_num_scheduled_tokens
        if not tokens:
            return call(scheduler_output, *args, **kwargs)
        event = _Dispatch(
            self.model_runner.cudagraph_manager,
            len(scheduler_output.num_scheduled_tokens),
            tokens,
            full and self._spec["mode"] == "graph",
        )
        result = event.run(call, scheduler_output, *args, **kwargs)
        if full:
            record = window.record
            record["replays"].append(event.replayed)
            if len(record["times_ns"]) == STEPS:
                # Defer disk I/O until the last sampled token has left the runner.
                window.done = True
                self._pending = True
                if min(record["positions"][-1]) == PROMPT + OUTPUT - 2:
                    self._flush()
        return result
