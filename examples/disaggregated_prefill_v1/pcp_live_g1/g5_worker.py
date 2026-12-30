# SPDX-License-Identifier: Apache-2.0
"""G5 opt-in PR #19884 decoder. A D may own this trial and help on the next."""

from __future__ import annotations

import os
import time
from contextlib import ExitStack, contextmanager, nullcontext
from dataclasses import replace
from pathlib import Path

import g52_plan
import torch
from g1_split import G1, attention_layers, temporary_method
from g1_verify import digest, require
from g1_worker import owner_state, prefill_tokens, save
from g2_bootstrap import engine
from g2_transport import counters, warm_owner
from g2_worker import G2Worker, MixedAppend, admit, layout_checks, read
from g2_worker import execution as append_execution
from g5_link import group_link
from g5_plan import details, resolve, topology, trial_dir, trials, wake_id, wake_prompt
from g5_sweeps import CHUNK_STEPS, WIDTH_STAGES, chunk_stage, fixed_width, phase_sweep
from g535_model import MOE
from vllm.config import set_current_vllm_config
from vllm.forward_context import get_forward_context, set_forward_context

from vllm_ascend.ops.rotary_embedding import update_cos_sin
from vllm_ascend.worker.worker import NPUWorker

execution = engine("group_execution")
padded_projection = engine("projection").padded_projection


def _projection_probes(spec):
    return spec.get("g54") or spec.get("g55") or spec.get("g58")


def _reuse_probe(spec):
    return spec.get("g53") or _projection_probes(spec)


def _retrieval(spec):
    return spec.get("g59") or _link_experiment(spec)


def _link_experiment(spec):
    return spec.get("g510") or spec.get("g511") or _readback_control(spec)


def _mixed_timing(spec):
    return any(spec.get(stage) for stage in ("g516", "g517", "g518", "g520", *WIDTH_STAGES))


def _layer_experiment(spec):
    return spec.get("g515") or _mixed_timing(spec)


def _readback_control(spec):
    return spec.get("g512") or spec.get("g513") or spec.get("g514") or _layer_experiment(spec)


def _same_options(peer, options):
    return (
        peer.get("prefix_audit") is options.get("prefix_audit")
        and peer.get("prefix_method") == options.get("prefix_method")
        and all(peer.get(key) == value for key, value in options.items())
    )


def _record_projections(record, spec, evidence):
    if _retrieval(spec):
        record.update(g59_arm=evidence["g59_arm"], g55=evidence["g55"])
    elif _projection_probes(spec):
        if "g55" in evidence:
            record["g55"] = evidence.pop("g55")
        record["g54"] = evidence


def wait_record(folder, name, timeout, *, poll_ms=10, root=None):
    root = root or folder
    deadline = time.monotonic() + timeout
    while not (folder / f"{name}.json").is_file():
        if (root / "skipped.json").exists() or any(root.glob("failed-*.json")):
            raise RuntimeError(f"Group aborted before {name}")
        if time.monotonic() >= deadline:
            raise TimeoutError(f"No {name} in {folder}")
        time.sleep(poll_ms / 1000)
    return read(folder, name)


@contextmanager
def projections(model, spec, route, rank):
    """Control projection padding or local operators without padding attention or KV."""
    n = spec["background"]
    rows = route.shard if rank else n + route.shard
    if _retrieval(spec):
        from g55_ops import operators

        # Bind the G5.8 operators without the layer-zero hooks or any tensor snapshots.
        trial = spec["g59_trial"]
        require(not spec["pad_projections"] and not trial["projections"], "Unexpected G5.9 projection padding")
        with operators(model, trial, spec["linear_backend"], rows, g58=True) as receipt:
            yield dict(g59_arm=trial["arm"], g55=receipt)
        return

    from g54_plan import MODULES

    active = spec["pad_projections"] and route.width > 1
    trial = spec.get("g54_trial")
    selected = trial["projections"] if trial else MODULES
    native_offset = n + rank * route.shard if rank else 0
    offset = native_offset if active and not (trial and trial["arm"] == "qkv_zero") else 0
    counts = dict.fromkeys(MODULES, 0)
    evidence = {}
    with ExitStack() as stack:
        if active:
            for index, layer in enumerate(model.model.layers):
                modules = (layer.self_attn.qkv_proj, layer.self_attn.o_proj, layer.mlp)
                for name, module in zip(MODULES, modules):
                    if name not in selected:
                        continue

                    def aligned(x, original=module.forward, field=name, layer_index=index):
                        require(len(x) == rows, "Unexpected local projection rows")
                        if trial:
                            require(counts[field] == layer_index, "Unexpected G5.4 projection layer order")
                        counts[field] += 1
                        return padded_projection(original, x, n + route.tokens, offset)

                    stack.enter_context(temporary_method(module, "forward", aligned))
        if spec.get("g55") or spec.get("g58"):
            from g55_ops import operators

            evidence["g55"] = stack.enter_context(
                operators(model, trial, spec["linear_backend"], rows, g58=spec.get("g58", False))
            )
        if trial:
            from g54_probe import layer_zero

            probe = stack.enter_context(layer_zero(model, route, rank, n, spec["g54_width"]))
        yield evidence
    if trial:
        evidence.update(
            arm=trial["arm"],
            projections=selected,
            rows=n + route.tokens if active else rows,
            offset=offset,
            counts=counts,
            layer_zero=probe.result(),
        )


class GroupAppend(MixedAppend):
    def check_commit(self):
        audit = self.record.get("g511")
        if audit is None:
            return super().check_commit()
        check = audit["check"]
        require(check in (("serial", "batched") if self.split else ("native",)), "Wrong KV readback method")
        start = time.monotonic_ns()
        if check == "batched":
            append_execution.verify_append_batched(self.layers, self.pages, self.written, self.layout)
            self.written = None
            self.record["kv_checked"] = True
        else:
            super().check_commit()
        end = time.monotonic_ns()
        audit.update(check_start_ns=start, check_end_ns=end, checked_tensors=2 * len(self.layers) if self.split else 0)

    def make_forward(self, batch):
        forward = execution.GroupForward(batch, self.channel, self.layout, self.record["width"])
        if getattr(self, "g530_timer", None) is not None:
            self.g530_timer.wrap_step(forward)
        return forward

    def projection_rows(self):
        return self.n + self.record["shard"]


class ReadbackControl(GroupAppend):
    """Keep identical tensor lifetimes when comparing full and disabled diagnostic KV reads."""

    @property
    def intermediate(self):
        # Chunking is independent of the dense/MoE forward and its KV storage policy.
        return "chunks" in self.record and self.record["chunk_index"] + 1 < self.record["chunks"]

    def _retained_tensors(self):
        require(
            self.written is not None
            and len(self.written) == len(self.layers) == self.layout.layers
            and all(len(pair) == 2 for pair in self.written),
            "Incomplete PCP append tensors",
        )
        return 2 * len(self.layers)

    def _verify_append(self):
        append_execution.verify_append_batched(self.layers, self.pages, self.written, self.layout)

    def check_commit(self):
        audit = self.record["g512"]
        method = audit["check"]
        require(method in (("batched", "no_readback") if self.split else ("native",)), "Wrong KV readback control")
        require(self.record["kv_checked"] is False, "Readback already completed")
        retained = self._retained_tensors() if self.split else 0
        start = time.monotonic_ns()
        if method == "batched":
            self._verify_append()
            self.record["kv_checked"] = True
        release = time.monotonic_ns()
        self.written = None
        end = time.monotonic_ns()
        audit.update(
            check_start_ns=start,
            release_start_ns=release,
            check_end_ns=end,
            retained_tensors=retained,
            checked_tensors=retained if method == "batched" else 0,
        )


class _MoeGroupForward(execution.GroupForward):
    @contextmanager
    def installed(self, layers):
        # MRv2 set up the owner's context for the complete scheduler allocation.
        # Run local experts on decode rows plus one shard. Preserve the logical
        # attention metadata and restore the original context before sampling.
        ctx = get_forward_context()
        original = ctx.additional_kwargs
        local = dict(original, num_tokens=self.rows, max_tokens_across_dp=self.rows, padded_num_tokens=self.rows)
        if original.get("mc2_mask") is not None:
            local["mc2_mask"] = original["mc2_mask"][: self.rows]
        ctx.additional_kwargs = local
        try:
            with super().installed(layers):
                yield
        finally:
            ctx.additional_kwargs = original


class _MoeAppend(ReadbackControl):
    architecture = MOE.architecture

    def make_forward(self, batch):
        return _MoeGroupForward(batch, self.channel, self.layout, self.record["width"])


class _LowMemoryMoeAppend(_MoeAppend):
    """Keep the original cache write, change the lifetime of its diagnostic copy."""

    def make_forward(self, batch):
        from g536_readback import OwnerReferences

        forward = super().make_forward(batch)
        audit = self.record["g512"]
        forward.written = OwnerReferences(self.layout, audit["check"])
        audit["reference_storage"] = forward.written.storage
        return forward

    def _retained_tensors(self):
        require(self.written is not None, "Missing G5.36 KV references")
        return self.written.retained_tensors(self.layers, self.record["g512"])

    def _verify_append(self):
        self.written.verify(self.layers, self.pages)


def _check_moe_replica(model, config):
    """Validate all ranks before opening the KV wire, including standby-only helpers."""
    require(
        type(model).__name__ == MOE.architecture
        and not config.parallel_config.enable_expert_parallel
        and model.config.num_experts == 128
        and model.config.num_experts_per_tok == 8
        and model.config.moe_intermediate_size == 768
        and model.config.hidden_size == MOE.hidden
        and len(model.model.layers) == MOE.layers,
        "G5.35 expects a full Qwen3-30B-A3B replica with local experts",
    )
    for block in model.model.layers:
        attn = block.self_attn
        require(
            attn.num_heads == MOE.query_heads
            and attn.num_kv_heads == MOE.kv_heads
            and attn.head_dim == MOE.dim
            and attn.q_size == MOE.query_heads * MOE.dim
            and attn.kv_size == MOE.kv_heads * MOE.dim
            and getattr(block.mlp, "experts", None) is not None,
            "Unexpected G5.35 QKV partition or dense feed-forward layer",
        )


class _AppendPrefix:
    """G5.24 transfers KV only after MixedAppend validates the live batch and retained prefix pages."""

    def __init__(self, worker, step):
        self.worker = worker
        self.step = step

    def installed(self, model):
        require(model is self.step.model, "Unexpected model for append prefix")
        return nullcontext()

    def history(self, layers, batch):
        worker, step = self.worker, self.step
        require(
            worker._g524_pending is not None
            and worker._wire is None
            and step.channel is None
            and step.record.get("warm_pages_match") is True,
            "Invalid deferred G5.24 prefix handoff",
        )
        request, prefix, hot = worker._g524_pending
        worker._transfer_prefix(worker._g2_folder, request, worker._g2_state, layers, step.prefix, prefix, hot)
        step.channel = worker._g2_channel
        step.started = counters(step.channel)
        step.record["g512"].update(worker._g511_warm)
        worker._g524_pending = None


class G5Worker(G2Worker):
    """Single-host experiment. Each worker joins at most one trial per wave."""

    _prepare_route = None
    _g540_probe = None
    _g540_pending = None

    def _select(self):
        root = Path.cwd().parent
        if not (root / "current.json").is_file():
            return False
        current = read(root, "current")
        if not hasattr(self, "_spec"):
            self._spec = read(root, "plan")
            self._trials = trials(self._spec)
            self._pool = topology(self._spec)
            self._device = int(os.environ["ASCEND_RT_VISIBLE_DEVICES"])
            require(Path.cwd().name == f"d{self._device}", "Wrong D working directory")
            if self._spec.get("g52"):
                self._waves = g52_plan.waves(self._spec)
        if self._spec.get("g52"):
            number = current["wave"]
            if getattr(self, "_wave_number", None) != number:
                require(type(number) is int and 0 <= number < len(self._waves), "Invalid G5.2 wave")
                require(getattr(self, "_g2_done", True), "G5.2 wave changed during a trial")
                require(current == g52_plan.selection(number, self._waves[number], self._pool), "Wrong G5.2 membership")
                self._wave_number = number
                self._assigned = current["by_device"].get(str(self._device))
            index = self._assigned
            if index is None:
                return False
        else:
            index = current["index"]
        if getattr(self, "_index", None) == index:
            return not self._g2_done
        require(getattr(self, "_g2_done", True) and 0 <= index < len(self._trials), "Overlapping G5 trials")
        trial = self._trials[index]
        if self._spec.get("g540_load"):
            from g540_probe import HelperProbe

            require(self._g540_pending is None, "G5.40 helper changed trials before executing its shard")
            self._g540_probe = None
            # Native controls have a one-card route. Observe the other three D workers too.
            if trial["helper_load"] and self._device != trial["owner"]:
                self._g540_probe = HelperProbe(trial_dir(root, trial), trial, self._device)
        self._wake_request = None
        self._wake_digest = None
        self._index = index
        self._route = resolve(self._pool, trial, trial["suffix"])
        self._prepare_route = None
        if trial.get("prepare_only") is True:
            from g534_worker import preparation_route

            self._prepare_route = preparation_route(self._spec, trial, self._pool, self._route)
            self._prepare_wire = self._prepare_record = None
        assignment = self._prepare_route or self._route
        if phase_sweep(self._spec):
            self._g524_pending = self._g511_warm = None
        self._g2_done = self._device not in assignment.members
        if self._g2_done:
            return False
        self._rank = assignment.rank(self._device)
        self._active_spec = self._spec
        if _retrieval(self._spec):
            require(
                not (_reuse_probe(self._spec) or self._spec.get("g56") or self._spec.get("g57")),
                "G5.9 must run without tensor probes",
            )
            self._active_spec = dict(self._spec, g59_trial=trial)
            if self._spec.get("g520"):
                # One resident worker serves both concurrency levels. Never change the shared plan.
                self._active_spec["background"] = trial["background"]
        elif _reuse_probe(self._spec):
            require(getattr(self, "_g53_pending", None) is None, "Incomplete G5.3 reuse sampler")
            self._active_spec = dict(self._spec, pad_projections=trial["pad_projections"])
            if _projection_probes(self._spec):
                self._active_spec.update(g54_trial=trial, g54_width=self._pool.rules[trial["suffix"]])
        self._cfg = replace(G1, half=trial["suffix"] // 2)
        if self._spec.get("g535_moe"):
            self._cfg = replace(self._cfg, layers=MOE.layers, kv_heads=MOE.kv_heads, dim=MOE.dim, hidden=MOE.hidden)
        self._g2_folder = self._g2_root = trial_dir(root, trial)
        self._g2_stack = ExitStack()
        self._g2_step = self._g2_channel = self._wire = None
        self._g21_label = ""
        if hasattr(self, "_g2_prefix"):
            del self._g2_prefix
        self._g2_plan = dict(
            mode=trial["mode"],
            port=trial["port"],
            model=self._spec["model"],
            background=self._active_spec["background"],
        )
        return True

    def _trial_link(self):
        if not _link_experiment(self._spec):
            return group_link(self._route, self._device, self._g2_plan["port"], self._cfg)
        if not hasattr(self, "_g510_groups"):
            from g510_link import ResidentGroups

            self._g510_groups = ResidentGroups(self._device)
        trial = self._trials[self._index]
        if self._prepare_route is not None:
            return self._g510_groups.link(self._prepare_route, dict(trial, variant="resident"), self._cfg)
        return self._g510_groups.link(self._route, trial, self._cfg)

    def shutdown(self):
        with ExitStack() as cleanup:
            cleanup.callback(super().shutdown)
            if hasattr(self, "_g510_groups"):
                cleanup.callback(self._g510_groups.close)
                cleanup.callback(self._g2_stack.close)
            if self._g540_pending is not None:
                cleanup.callback(self._g540_pending.close)

    def _hot_options(self):
        if not _layer_experiment(self._spec):
            return {}
        from g514_plan import hot_settings

        trial = self._trials[self._index]
        audit_slots = ("audit", "audit_stock", "audit_tuned", "drain")
        if fixed_width(self._spec):
            if phase_sweep(self._spec):
                from g524_plan import AUDITS, projection_settings
            else:
                from g521_plan import AUDITS, projection_settings

            options = projection_settings(trial)
            audit_slots = (*AUDITS, "drain")
            require(
                self._route.width == trial["g521_width"]
                and self._route.owner == trial["owner"]
                and self._route.tokens == trial["suffix"]
                and self._spec["background"] == trial["background"],
                "Unexpected group width, owner, append length or decode load",
            )
        elif self._spec.get("g520"):
            from g520_plan import projection_settings

            options = projection_settings(trial)
        elif self._spec.get("g518"):
            from g518_plan import projection_settings

            options = projection_settings(trial)
        else:
            options = hot_settings(trial["slot"], repeated=self._spec.get("g516"), collective=self._spec.get("g517"))
        require(
            type(trial.get("poll_ms")) is int
            and all(trial.get(key) == value for key, value in options.items())
            and (options["hot_method"] == "native") == (self._route.width == 1)
            and (trial["slot"] in audit_slots) == trial["prefix_audit"],
            "Invalid G5.15 polling or exchange plan",
        )
        return options

    def _chunked(self):
        stage = chunk_stage(self._spec)
        if not stage:
            return False
        chunks = self._spec["chunks"]
        allowed = (1, *CHUNK_STEPS.values()) if stage == "g539_chunked" else (1, CHUNK_STEPS[stage])
        require(
            type(chunks) is int and chunks in allowed and self._trials[self._index]["chunks"] == chunks,
            "Unexpected decoder step count",
        )
        return chunks > 1

    def _configure_hot(self, wire, hot, prefix):
        method = hot["hot_method"]
        if self._chunked():
            from g526_worker import chunk_view

            require(method == "gather", "Expected AllGather on every PCP step")
            chunks = self._spec["chunks"]
            cfg, _, _ = chunk_view(self._cfg, self._route, 0, chunks)
            wire.configure_chunk(cfg, chunks=chunks, audit=prefix["prefix_audit"])
        elif method == "gather":
            wire.configure_hot(method, audit=prefix["prefix_audit"])
        else:
            wire.configure_hot(method)

    def _prefix_options(self):
        if not (self._spec.get("g513") or self._spec.get("g514") or _layer_experiment(self._spec)):
            return {}
        trial = self._trials[self._index]
        check = trial["check"]
        audit = trial.get("prefix_audit")
        require(
            check in ("native", "batched", "no_readback", "drain")
            and (check == "native") == (self._route.width == 1)
            and audit is (check in ("batched", "drain")),
            "Invalid G5.13 prefix audit plan",
        )
        if self._spec.get("g514") or _layer_experiment(self._spec):
            method = trial.get("prefix_method")
            if _layer_experiment(self._spec):
                expected = "native" if self._route.width == 1 else "packed"
            else:
                expected = "packed" if audit else trial["slot"]
            require(
                method in ("native", "indexed", "spans", "packed")
                and method == expected
                and (method == "native") == (check == "native"),
                "Invalid G5.14 prefix transport",
            )
            options = dict(prefix_audit=audit, prefix_method=method)
            if phase_sweep(self._spec):
                options["prefix_phase"] = trial["prefix_phase"]
            return options
        return dict(prefix_audit=audit)

    def _warm(self, folder, plan, model, request, metadata):
        prefix = self._prefix_options()
        hot = self._hot_options()
        state = owner_state(self, plan["model"])
        if self._spec.get("g535_moe"):
            _check_moe_replica(model, self.vllm_config)
        layers = attention_layers(model, self._cfg)
        pages = layout_checks.check_prime(metadata, layers, self._cfg)
        if prefix.get("prefix_phase") == "append":
            # Retain only page IDs, not KV or the prime forward's attention metadata.
            self._g2_state = state
            self._g2_prefix = pages.clone()
            self._g524_pending = (request, prefix, hot)
            return
        if self._prepare_route is not None:
            from g534_worker import HOT, PREFIX

            self._transfer_prefix(folder / "prepare", request, state, layers, pages, dict(PREFIX), HOT, standby=True)
            self._prepare_prime, self._prepare_timing = request, self._g511_warm
            self._prepare_wire, self._wire, self._g2_channel = self._wire, None, None
        self._transfer_prefix(folder, request, state, layers, pages, prefix, hot)

    def _transfer_prefix(self, folder, request, state, layers, pages, prefix, hot, *, standby=False):
        route, cfg = self._prepare_route if standby else self._route, self._cfg
        options = {**prefix, **hot}
        # The phase is part of the handshake, never an argument to the wire protocol.
        phase = prefix.pop("prefix_phase", None)
        timing = {} if _readback_control(self._spec) else None
        if self._spec.get("g511") or timing is not None:
            start = time.monotonic_ns()
        if route.width > 1:
            for device in route.order[1:]:
                peer = read(folder, f"join-{device}")
                ticket = wake_id(self._spec, self._trials[self._index], device)
                require(
                    peer["visible"] == str(device)
                    and peer["model"] == state["model"]
                    and _same_options(peer, options)
                    and peer.get("wake_prompt_sha256") == digest(wake_prompt(ticket))
                    and peer["route"] == details(route),
                    f"Unexpected helper or wake prompt on D{device}",
                )
            save(folder / "open.json", dict(request=request, route=details(route), **options))
            self._wire = self._g2_stack.enter_context(self._trial_link())
            signature = (
                self._wire.warm_owner(layers, pages, timing=timing, **prefix)
                if timing is not None
                else self._wire.warm_owner(layers, pages)
            )
            if self._spec.get("g514") or _layer_experiment(self._spec):
                wait_start = time.monotonic_ns()
            for device in route.order[1:]:
                peer = wait_record(
                    folder,
                    f"warm-{device}",
                    self._spec["timeout"],
                    poll_ms=hot.get("poll_ms", 10),
                    root=self._g2_folder,
                )
                require(
                    _same_options(peer, options) and peer["prefix_sha256"] == signature and peer["request"] == request,
                    "Warm prefix mismatch",
                )
            if self._spec.get("g514") or _layer_experiment(self._spec):
                self._wire.prefix_stats["peer_wait_ms"] = (time.monotonic_ns() - wait_start) / 1e6
            if hot:
                self._configure_hot(self._wire, hot, prefix)
            self._g2_channel = self._wire.hot
        elif options.get("prefix_audit") is False:
            # A local decoder already owns the physical pages. Only the diagnostic hash required a gather.
            signature = None
            timing = dict(prefix_gather_ms=0.0, prefix_broadcast_ms=0.0, prefix_hash_ms=0.0, prefix_ack_ms=0.0)
        else:
            signature = (
                warm_owner(None, layers, pages, cfg, timing=timing)
                if timing is not None
                else warm_owner(None, layers, pages, cfg)
            )
        if self._spec.get("g511") or timing is not None:
            self._g511_warm = dict(warm_start_ns=start, warm_end_ns=time.monotonic_ns())
            if phase is not None:
                self._g511_warm["prefix_phase"] = phase
            if timing is not None:
                self._g511_warm["prefix"] = timing
                if (self._spec.get("g514") or _layer_experiment(self._spec)) and route.width > 1:
                    self._g511_warm["transport"] = self._wire.prefix_stats
        if phase != "append" and not standby:
            self._g2_state = state
            self._g2_prefix = pages.clone()
        save(folder / "warm.json", dict(**state, request=request, prefix_sha256=signature, **options))

    def _profile_step(self, stack, model, transfer):
        if self._spec.get("g530_profile"):
            from g530_plan import selected_layers

            layers = selected_layers(self._spec, self._trials[self._index])
            if layers:
                from g530_probe import profile

                return stack.enter_context(profile(model, transfer, layers))
        return None

    def _mixed(self, call, output, folder, plan):
        entered = time.monotonic_ns() if _mixed_timing(self._spec) else None
        armed = read(folder, "armed")
        require(all(armed.get(k) == v for k, v in plan.items()), "G5 armed config changed")
        trial = self._trials[self._index]
        cfg, route, fields = self._cfg, self._route, {}
        index = 0
        if self._chunked():
            from g526_worker import ChunkSequence, chunk_view

            chunks = self._spec["chunks"]
            if not hasattr(self, "_g526"):
                self._g526 = ChunkSequence(chunks)
            index = len(self._g526.steps)
            cfg, route, fields = chunk_view(self._cfg, self._route, index, chunks)
            req, peers = self._g526.admit(output, armed, self._cfg, cfg)
            folder = folder / f"chunk-{index}"
            folder.mkdir(exist_ok=True)
            if index and route.width > 1:
                self._wire.configure_chunk(cfg, chunks=chunks, audit=trial["prefix_audit"])
                self._g2_channel = self._wire.hot
            actual = armed["suffix"]
        else:
            req, peers = admit(output, armed, cfg)
            actual = output.num_scheduled_tokens[req.req_id]
        step_type = ReadbackControl if _readback_control(self._spec) else GroupAppend
        if self._spec.get("g535_moe"):
            step_type = _MoeAppend
            if self._spec.get("g536_graph") and self._spec.get("g536_low_memory") and route.width > 1:
                step_type = _LowMemoryMoeAppend
        require(
            resolve(self._pool, trial, actual) == self._route and route.owner == self._device,
            "Actual append changed groups",
        )
        require(self._g2_state == owner_state(self, plan["model"]), "Owner changed since prime")
        step = step_type(folder, self.model_runner.get_model(), armed, req, self._g2_state, layout=cfg)
        step.prepare(peers, self._g2_prefix, self._g2_channel)
        step.record.update(fields)
        probe = None
        if entered is not None:
            step.record["g516"] = dict(worker_entry_ns=entered)
        if self._spec.get("g511"):
            check = self._trials[self._index]["check"]
            step.record["g511"] = dict(check="serial" if check == "drain" else check, **self._g511_warm)
        if _readback_control(self._spec):
            check = trial["check"]
            step.record["g512"] = dict(check="batched" if check == "drain" else check)
            if index:
                step.record["g512"]["prefix_phase"] = trial["prefix_phase"]
            elif phase_sweep(self._spec) and trial["prefix_phase"] == "append":
                require(self._g524_pending is not None and step.split, "Missing G5.24 deferred prime")
                probe = _AppendPrefix(self, step)
            else:
                step.record["g512"].update(self._g511_warm)
        hashes = [digest(step.tokens[j : j + route.shard]) for j in range(0, route.tokens, route.shard)]
        step.record.pop("suffix_ids_sha256")
        step.record.update(
            route=details(route),
            width=route.width,
            shard=route.shard,
            shard_hashes=hashes,
            pad_projections=self._active_spec["pad_projections"] and step.split,
        )
        if _reuse_probe(self._spec):
            step.record["g53_arm"] = self._trials[self._index]["arm"]
        if self._spec.get("g52"):
            number = self._wave_number
            ready = g52_plan.rendezvous(
                folder.parent, number, self._waves[number], self._trials[self._index], self._spec["timeout"]
            )
            step.record.update(g52_wave=number, g52_ready_ns=ready)
        with ExitStack() as stack:
            if self._spec.get("g56") or self._spec.get("g57"):
                from g56_plan import PROJECTIONS
                from g56_probe import capture
                from g57_plan import PROJECTIONS as FOCUSED

                require(route.width == 1 and not step.split, "Projection replay requires native mixed steps")
                selected = FOCUSED if self._spec.get("g57") else PROJECTIONS
                snapshot = stack.enter_context(capture(step.model, step.n + route.tokens, selected))
            stack.enter_context(step.model_step(probe=probe) if probe is not None else step.model_step())
            stack.enter_context(step.sampler())
            evidence = stack.enter_context(projections(step.model, self._active_spec, route, 0))
            step.g530_timer = self._profile_step(stack, step.model, step.channel)
            result = call()
        if step.g530_timer is not None:
            step.record["g530"] = step.g530_timer.receipt()
            step.g530_timer = None
        if probe is not None:
            require(self._g524_pending is None, "Missing G5.24 append handoff")
        if self._spec.get("g57"):
            from g57_probe import replay

            step.record["g57"] = replay(snapshot, step.n, self._trials[self._index], self._spec)
        if self._spec.get("g56"):
            # Run after the serving forward and outside all hooks, including the mixed row counter.
            step.record["g56"] = snapshot.replay(step.n, self._trials[self._index], self._spec["tile_k"])
        _record_projections(step.record, self._spec, evidence)
        if self._spec.get("g52"):
            step.record["mixed_start_ns"] = step.model_start
        if entered is not None:
            step.record["g516"]["mixed_start_ns"] = step.model_start
        self._g2_step = step
        step.channel = None
        if self._wire is not None:
            if step.intermediate:
                self._wire.finish_step()
            else:
                self._wire.finish()
            if _layer_experiment(self._spec):
                step.record["g515"] = self._wire.hot.receipt()
        if step.intermediate:
            self._g526.steps.append(step)
            self._g2_prefix = step.pages
            step.record["teardown_ms"] = 0.0
            return result
        if self._spec.get("g537_frequency") and self._branch_index + 1 < trial["injections"]:
            # Do not close the resident link, or extend the shared 8192-token prefix.
            step.record["teardown_ms"] = 0.0
            return result
        if self._prepare_route is not None:
            from g534_worker import receipt

            require(not step.split and self._wire is None and self._g2_channel is None, "Unexpected standby exchange")
            self._prepare_record = receipt(
                self._prepare_wire, self._prepare_route, self._route, self._g2_state, self._prepare_prime, step.record
            )
            self._prepare_record.update(self._prepare_timing)
        self._close_link(step)
        self._prepare_wire = None
        if _link_experiment(self._spec) and self._wire is not None:
            step.record["g510"] = self._wire.lifecycle
            if self._chunked():
                for previous in self._g526.steps:
                    previous.record["g510"] = self._wire.lifecycle
        self._wire = None
        return result

    def _reuse(self, step, req, size):
        if not self._chunked():
            if self._prepare_route is not None:
                # Keep the extra diagnostic write out of the background decode interval.
                save(self._g2_folder / "prepare" / "worker.json", self._prepare_record)
            return super()._reuse(step, req, size)
        self._g526.verify_previous(step, req)
        super()._reuse(step, req, size)
        for previous in self._g526.steps:
            previous.finish()
        del self._g526

    @torch.inference_mode()
    def _help(self, local_request):
        phases = self._helper_phases(local_request)
        # Ordinary trials complete synchronously. Only a loaded G5.40 helper
        # yields a live resident link, before installing any forward contexts.
        if next(phases, False):
            self._g540_pending = phases

    @torch.inference_mode()
    def _resume_helper(self):
        phases, self._g540_pending = self._g540_pending, None
        require(phases is not None, "G5.40 missing early KV transfer")
        try:
            require(not next(phases, False) and self._g2_done, "Incomplete G5.40 helper forward")
        finally:
            phases.close()

    def _helper_phases(self, local_request):
        route, rank, device, cfg = self._prepare_route or self._route, self._rank, self._device, self._cfg
        folder, plan = self._g2_folder, self._g2_plan
        if self._prepare_route is not None:
            from g534_worker import HOT, PREFIX, standby

            folder = folder / "prepare"
            prefix, hot = dict(PREFIX), HOT
        else:
            prefix = self._prefix_options()
            hot = self._hot_options()
        options = {**prefix, **hot}
        phase = prefix.pop("prefix_phase", None)
        state = owner_state(self, plan["model"])
        model = self.model_runner.get_model()
        if self._spec.get("g535_moe"):
            _check_moe_replica(model, self.vllm_config)
        else:
            require(type(model).__name__ == "Qwen3ForCausalLM", "Unexpected helper model")
        save(
            folder / f"join-{device}.json",
            dict(
                **state,
                route=details(route),
                local_request=local_request,
                wake_prompt_sha256=self._wake_digest,
                **options,
            ),
        )
        opened = wait_record(
            folder, "open", self._spec["timeout"], poll_ms=hot.get("poll_ms", 10), root=self._g2_folder
        )
        require(
            opened["route"] == details(route) and _same_options(opened, options),
            "Owner opened a different group or prefix audit mode",
        )
        with self._trial_link() as wire:
            prefixes, signature = wire.warm_helper(**prefix)
            if hot:
                self._configure_hot(wire, hot, prefix)
            warm = dict(request=opened["request"], prefix_sha256=signature, **options)
            if self._spec.get("g514") or _layer_experiment(self._spec):
                warm["transport"] = wire.prefix_stats
            if self._prepare_route is not None:
                started = time.monotonic_ns()
            save(folder / f"warm-{device}.json", warm)
            if self._g540_probe is not None:
                # Let MRv2 finish the wake request and serve real local decodes
                # before lending the next cached step to the append.
                yield True
            receipts = []
            steps = self._spec["chunks"] if self._chunked() else 1
            branching = self._spec.get("g537_frequency", False)
            if branching:
                trial = self._trials[self._index]
                steps = trial["injections"]
            if self._prepare_route is not None:
                record = standby(self, wire, state, opened["request"], prefixes, wait_record, started)
                receipts.append((folder, record))
                steps = 0
            for index in range(steps):
                target, part, fields = folder, route, {}
                if branching:
                    target = folder / f"event-{index:02d}"
                    if index:
                        wire.next_branch(trial["prefix_audit"])
                elif steps > 1:
                    from g526_worker import chunk_view

                    target = folder / f"chunk-{index}"
                    cfg, part, fields = chunk_view(self._cfg, route, index, steps)
                    if index:
                        wire.configure_chunk(cfg, chunks=steps, audit=prefix["prefix_audit"])
                entry = wait_record(target, "entry", self._spec["timeout"], poll_ms=hot.get("poll_ms", 10), root=folder)
                require(entry["route"] == details(part) and entry["mode"] == "C", "Unexpected group entry")
                if phase_sweep(self._spec):
                    require(entry["g512"]["prefix_phase"] == phase, "Unexpected entry prefix phase")
                require(
                    all(entry.get(k) == v for k, v in fields.items())
                    and (
                        not receipts
                        or (
                            all(entry["request"] != item["request"] for _, item in receipts)
                            if branching
                            else entry["request"] == receipts[0][1]["request"]
                        )
                    ),
                    "Unexpected PCP continuation on helper",
                )
                start = counters(wire.hot)
                with ExitStack() as stack:
                    stack.enter_context(set_current_vllm_config(self.vllm_config))
                    stack.enter_context(set_forward_context(None, self.vllm_config, num_tokens=part.shard))
                    evidence = stack.enter_context(projections(model, self._active_spec, part, rank))
                    history = {"retain": True} if not branching and index + 1 < steps else {}
                    timer = self._profile_step(stack, model, wire.hot)
                    if timer is not None:
                        history["step_hook"] = timer.wrap_step
                    ids, counts = execution.helper_forward(
                        model, wire.hot, cfg, part.width, rank, prefixes, update_cos_sin, **history
                    )
                if index + 1 < steps:
                    wire.finish_step()
                else:
                    wire.finish()
                traffic = counters(wire.hot, start)
                if timer is not None:
                    traffic["g530"] = timer.receipt()
                if hot:
                    traffic["g515"] = wire.hot.receipt()
                _record_projections(traffic, self._spec, evidence)
                token_hash = digest(ids.cpu().tolist())
                require(token_hash == entry["shard_hashes"][rank], "Wrong helper shard")
                record = dict(
                    **state,
                    **traffic,
                    route=details(part),
                    rank=rank,
                    counts=counts,
                    request=entry["request"],
                    shard_sha256=token_hash,
                    prefix_sha256=signature,
                    **options,
                    **fields,
                )
                receipts.append((target, record))
        require(owner_state(self, plan["model"]) == state, "Helper default group changed")
        for target, record in receipts:
            if _link_experiment(self._spec):
                record["g510"] = wire.lifecycle
            save(target / f"helper-{device}.json", record)
        self._g2_done = True

    def _wake_decode(self, output):
        """Bind an exact wake prompt at admission, then wait for that engine request's cached decode."""
        sizes = output.num_scheduled_tokens
        if self._wake_request in (getattr(output, "finished_req_ids", None) or ()):
            self._wake_request = self._wake_digest = None
        if output.scheduled_new_reqs:
            ticket = wake_id(self._spec, self._trials[self._index], self._device)
            expected = wake_prompt(ticket)
            for req in output.scheduled_new_reqs:
                ids = prefill_tokens(req)
                if ids is None or len(ids) != len(expected) or list(ids) != expected:
                    continue
                require(self._wake_request is None, "Ambiguous G5 wake requests")
                self._wake_request = req.req_id
                self._wake_digest = digest(list(ids))
            return False
        return (
            self._wake_request is not None
            and sizes == {self._wake_request: 1}
            and list(output.scheduled_cached_reqs.req_ids) == [self._wake_request]
        )

    def _observe_reuse(self, step, output, *args, **kwargs):
        from g53_probe import ReuseProbe

        # G2 releases the mixed step after checking its pages, before the actual reuse forward.
        probe = ReuseProbe(step, output.scheduled_new_reqs[0].req_id)
        with probe.installed():
            result = super().execute_model(output, *args, **kwargs)
        if not probe.done:
            self._g53_pending = probe
        return result

    def sample_tokens(self, *args, **kwargs):
        probe = getattr(self, "_g53_pending", None)
        if probe is None:
            return super().sample_tokens(*args, **kwargs)
        try:
            with probe.installed():
                result = super().sample_tokens(*args, **kwargs)
            require(probe.done, "Missing G5.3 reuse logits")
            return result
        finally:
            self._g53_pending = None

    def execute_model(self, scheduler_output, *args, **kwargs):
        return self._execute_selected(self._select(), scheduler_output, *args, **kwargs)

    def _execute_selected(self, active, scheduler_output, *args, **kwargs):
        probe = self._g540_probe
        if probe is not None:
            try:
                if probe.observe(scheduler_output, prefill_tokens):
                    if active:
                        self._resume_helper()
                    probe.finish()
                    self._g540_probe = None
                    return NPUWorker.execute_model(self, scheduler_output, *args, **kwargs)
            except Exception as exc:
                save(probe.path.parent / f"failed-{self._device}.json", dict(error=str(exc)))
                raise
        if active:
            if self._rank == 0:
                step = self._g2_step
                if (
                    _reuse_probe(self._spec)
                    and step is not None
                    and len(scheduler_output.scheduled_new_reqs) == 1
                    and list(scheduler_output.num_scheduled_tokens.values()) == [step.layout.block]
                ):
                    return self._observe_reuse(step, scheduler_output, *args, **kwargs)
                return super().execute_model(scheduler_output, *args, **kwargs)
            # Join only on an isolated, cached one-token wake step.
            # Run on the worker thread before the runner prepares its own decode step and RoPE.
            try:
                if self._wake_decode(scheduler_output):
                    self._help(self._wake_request)
                    self._wake_request = self._wake_digest = None
            except Exception as exc:
                save(self._g2_folder / f"failed-{self._device}.json", dict(error=str(exc)))
                raise
        return NPUWorker.execute_model(self, scheduler_output, *args, **kwargs)
