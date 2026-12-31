# SPDX-License-Identifier: Apache-2.0
"""Run only exact, uniform background decode shapes on MRv2 ACL graphs."""

from __future__ import annotations

import os
from dataclasses import replace

import torch
from g1_split import temporary_method
from g1_verify import require
from g1_worker import save
from g5_sweeps import owner_sequences
from g5_worker import G5Worker
from g536_config import capture_sizes, decoder_mode, four_streams_only, kv_bytes, record_owner_capacity


def _memory_snapshot():
    # Query after timing. Device free bytes include other processes, while the
    # allocator peak belongs to this worker and spans the deployment.
    free, total = torch.npu.mem_get_info()
    return dict(free_bytes=free, total_bytes=total, peak_allocated_bytes=torch.npu.max_memory_allocated())


def _exact(desc, size):
    return desc.cg_mode.name == "FULL" and desc.num_tokens == desc.num_reqs == size and desc.uniform_token_count == 1


def runtime(worker):
    """Inspect the initialized manager, after the platform and the attention backend have resolved the mode."""
    spec, cfg = worker._spec, worker.vllm_config
    manager = worker.model_runner.cudagraph_manager
    memory = spec.get("g536_memory")
    mode = decoder_mode(spec["g536_mode"], memory, worker._device)
    if memory:
        require(
            spec.get("g536_low_memory") is True
            and os.environ.get("HCCL_BUFFSIZE") == str(memory["hccl_mb"])
            and cfg.cache_config.kv_cache_memory_bytes == kv_bytes(memory, worker._device)
            and cfg.cache_config.block_size == 128,
            "Wrong G5.36 decoder HCCL or KV memory budget",
        )
    require(
        spec.get("g536_graph") is True
        and spec.get("g535_moe") is True
        and mode in ("eager", "graph")
        and cfg.parallel_config.tensor_parallel_size == cfg.parallel_config.data_parallel_size == 1
        and cfg.model_config.enforce_eager is (mode == "eager")
        and cfg.compilation_config.mode == 0,
        "G5.36 needs TP/DP=1, uncompiled model code and the planned execution mode",
    )
    expected = "FULL_DECODE_ONLY" if mode == "graph" else "NONE"
    require(
        manager.cudagraph_mode.name == expected, f"G5.36 expected effective {expected}, got {manager.cudagraph_mode}"
    )
    sizes = capture_sizes(four_streams_only(spec), spec.get("owner_loads")) if mode == "graph" else []
    captured = sorted(desc.num_tokens for desc in manager.graphs if _exact(desc, desc.num_tokens))
    require(
        captured == sizes and len(manager.graphs) == len(sizes), f"Unexpected G5.36 captures {captured}, need {sizes}"
    )
    info = dict(mode=mode, effective_mode=expected, captured=captured)
    sequences = owner_sequences(spec.get("owner_loads"))
    if record_owner_capacity(spec):
        scheduler = cfg.scheduler_config
        require(
            spec.get("g540_load") is True
            and scheduler.max_num_seqs == (sequences if mode == "graph" else 24)
            and scheduler.max_num_batched_tokens == spec["budget"],
            "Wrong G5.40 mixed-step capacity",
        )
        info.update(max_num_seqs=scheduler.max_num_seqs, budget=scheduler.max_num_batched_tokens)
    return info


class _Dispatch:
    """Keep the runner's DP=1 descriptor API. Observe completed replays, never infer a hit from graph selection."""

    def __init__(self, manager, requests, tokens, replay):
        self.manager = manager
        self.requests = requests
        self.tokens = tokens
        self.replay = replay
        self.descriptor = None
        self.replayed = False
        self.original_dispatch = manager.dispatch
        self.original_fullgraph = manager.run_fullgraph

    def dispatch(self, num_reqs, num_tokens, uniform_token_count, *args, **kwargs):
        require(
            self.descriptor is None and num_reqs == self.requests and num_tokens == self.tokens,
            "Unexpected G5.36 MRv2 dispatch shape or multiple dispatches",
        )
        desc = self.original_dispatch(num_reqs, num_tokens, uniform_token_count, *args, **kwargs)
        if self.replay:
            require(
                uniform_token_count == 1 and _exact(desc, num_reqs) and desc in self.manager.graphs,
                f"G5.36 missing exact decode graph for {num_reqs} requests: {desc}",
            )
        else:
            # MRv2 may pad a one-token prime to a larger decode graph. Return the
            # same unpadded descriptor as need_eager=True before input construction.
            require(desc.cg_mode.name in ("NONE", "FULL"), "Unexpected piecewise dispatch")
            if desc.cg_mode.name == "FULL":
                desc = replace(
                    desc,
                    cg_mode=type(desc.cg_mode).NONE,
                    num_tokens=num_tokens,
                    num_reqs=num_reqs,
                    uniform_token_count=None,
                    max_query_len=None,
                )
            require(desc.num_tokens == num_tokens and desc.num_reqs == num_reqs, "Padded G5.36 eager step")
        self.descriptor = desc
        return desc

    def fullgraph(self, desc):
        require(self.replay and self.descriptor == desc and not self.replayed, "Unexpected G5.36 graph replay")
        result = self.original_fullgraph(desc)
        self.replayed = True
        return result

    def run(self, call, *args, **kwargs):
        with (
            temporary_method(self.manager, "dispatch", self.dispatch),
            temporary_method(self.manager, "run_fullgraph", self.fullgraph),
        ):
            result = call(*args, **kwargs)
        require(self.descriptor is not None and self.replayed == self.replay, "Missing G5.36 dispatch or replay")
        return result


class G536Worker(G5Worker):
    """Only the D worker in the paired G5.36 deployments installs this policy."""

    def _execute_selected(self, active, output, *args, **kwargs):
        call = super()._execute_selected
        if not hasattr(self, "_spec") or not output.total_num_scheduled_tokens:
            return call(active, output, *args, **kwargs)

        if not hasattr(self, "_g536_runtime"):
            self._g536_runtime = runtime(self)
            self._g536_decode_only = self._g536_runtime["mode"] == "graph"
        owner = active and self._rank == 0
        sizes = output.num_scheduled_tokens
        n = len(sizes)
        tokens = output.total_num_scheduled_tokens
        target = False
        if owner:
            if getattr(self, "_g536_index", None) != self._index:
                self._g536_index = self._index
                self._g536_record = dict(
                    **self._g536_runtime,
                    index=self._index,
                    owner=self._device,
                    background=self._g2_plan["background"],
                    before={},
                    after={},
                )
            record = self._g536_record
            load = record["background"]
            primed = hasattr(self, "_g2_prefix")
            prior = self._g2_step
            mixed = prior is not None
            target = (
                primed
                and not output.scheduled_new_reqs
                and n in ((load, load + 1) if mixed else (load,))
                and all(size == 1 for size in sizes.values())
            )

        # Helpers run the PCP shard directly, outside the runner. Their ordinary
        # wake steps as well as all untimed single-request tails stay eager.
        event = _Dispatch(self.model_runner.cudagraph_manager, n, tokens, target and self._g536_decode_only)
        result = event.run(call, active, output, *args, **kwargs)
        if owner:
            if target:
                counts = record["after" if mixed else "before"].setdefault(str(n), dict(steps=0, replays=0))
                counts["steps"] += 1
                counts["replays"] += int(event.replayed)
            elif not primed and hasattr(self, "_g2_prefix"):
                record["prime_tokens"] = tokens
            elif self._g2_step is not None and self._g2_step is not prior:
                # An additional chunk replaces the mixed step without admitting a new request.
                if not mixed:
                    record["mixed_tokens"] = tokens
                if self._spec.get("g539_chunked"):
                    record.setdefault("mixed_steps", []).append(tokens)
            elif self._g2_done:
                record["reuse_tokens"] = tokens
                # The benchmark has already drained every background stream.
                if "max_num_seqs" in record:
                    record["npu_memory"] = _memory_snapshot()
                save(self._g2_folder / "g536.json", record)
        return result
