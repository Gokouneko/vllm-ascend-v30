# SPDX-License-Identifier: Apache-2.0
"""One isolated G2 session. Keep the scheduler's logical batch and the original sampler."""

from __future__ import annotations

import json
import sys
import time
from contextlib import ExitStack, contextmanager
from pathlib import Path

import torch
from g1_link import link
from g1_split import G1, attention_layers, temporary_method
from g1_verify import digest, require
from g1_worker import Append, owner_state, prefill_tokens, save
from g2_bootstrap import engine
from g2_transport import counters, warm_owner, wire
from g21_runtime import DEFERRED, HotTransfer, arm_label
from vllm.forward_context import get_forward_context

from vllm_ascend.ops.rotary_embedding import update_cos_sin
from vllm_ascend.worker.worker import NPUWorker

layout_checks = engine("layout")
execution = engine("execution")


def read(folder, name):
    return json.loads((folder / f"{name}.json").read_text())


def admit(output, armed, layout=None, *, prompt_end=None):
    layout = G1 if layout is None else layout
    n = armed["background"]
    suffix = 2 * layout.half
    sizes = output.num_scheduled_tokens
    cached = output.scheduled_cached_reqs
    require(
        n >= 1
        and len(sizes) == n + 1
        and output.total_num_scheduled_tokens == n + suffix
        and len(output.scheduled_new_reqs) == 1
        and not output.scheduled_spec_decode_tokens
        and not getattr(output, "preempted_req_ids", None)
        and not getattr(cached, "resumed_req_ids", None),
        "Expected a single complete new append with active decodes and no preemption",
    )
    req = output.scheduled_new_reqs[0]
    prompt = prefill_tokens(req)
    require(
        sizes.get(req.req_id) == suffix
        and req.num_computed_tokens == layout.prefix
        and prompt is not None
        and len(prompt) == (layout.end if prompt_end is None else prompt_end)
        and digest(list(prompt)) == armed["prompt_sha256"]
        and getattr(getattr(req, "sampling_params", None), "prompt_logprobs", None) is None,
        f"New request is not the armed {layout.prefix} + {suffix} append",
    )
    peers = [k for k in sizes if k != req.req_id]
    require(
        len(cached.req_ids) == n and set(peers) == set(cached.req_ids) and all(sizes[k] == 1 for k in peers),
        "Expected exactly one scheduled token per cached peer",
    )
    matched = []
    for item in armed["background_requests"]:
        ids = (item["request_id"], item.get("response_id"))
        hits = [k for k in peers if any(token and token in k for token in ids)]
        require(len(hits) == 1, "Unexpected background request in mixed step")
        matched.extend(hits)
    require(len(matched) == n and set(matched) == set(peers), "Missing or repeated background request")
    return req, peers


class MixedAppend(Append):
    @property
    def intermediate(self):
        return self.record.get("chunks") == 2 and self.record.get("chunk_index") == 0

    def prepare(self, peers, pages, channel):
        self.n = len(peers)
        self.tail = None
        self.prefix = pages
        self.channel = channel
        self.started = counters(channel)
        self.written = None
        self.record.update(peers=peers, scheduled=len(self.tokens) + self.n, kv_checked=False)
        self.model_start = None

    def make_forward(self, batch):
        return execution.MixedForward(batch, self.channel, self.layout, paired=self.record.get("layout") == "Z")

    def projection_rows(self):
        return self.n + (self.layout.half if self.split else self.layout.half * 2)

    @contextmanager
    def model_step(self, probe=None):
        original = self.model.forward
        cfg = self.layout

        def forward(input_ids, positions, *args, **kwargs):
            require(
                self.model_start is None and input_ids is not None and kwargs.get("inputs_embeds") is None,
                "Expected one token-only mixed forward",
            )
            md = get_forward_context().attn_metadata
            batch = layout_checks.check_mixed(md, self.layers, input_ids, positions, self.tokens, self.n, cfg)
            require(torch.equal(batch.pages[: len(self.prefix)], self.prefix), "Warm prefix pages were replaced")
            self.pages = batch.pages.clone()
            self.record.update(
                warm_pages_match=True, decode_lengths=batch.lengths[:-1], decode_ids=input_ids[: self.n].cpu().tolist()
            )
            if probe is not None:
                probe.history(self.layers, batch)
            # H must not enter a receive until D has checked the actual layout and retained pages.
            save(self.folder / "entry.json", self.record)
            if self.split and "decision" in self.record:
                from g4_runtime import confirm

                confirm(self.folder, self.record, self.channel, cfg)
            self.model_start = time.monotonic_ns()
            if self.split:
                mixed = self.make_forward(batch)
                hidden = mixed.run(self.layers, original, input_ids, positions, args, kwargs, update_cos_sin)
                self.written = mixed.written
            else:
                hidden = original(input_ids, positions, *args, **kwargs)
            require(
                hidden.shape == (len(input_ids), cfg.hidden) and hidden.dtype == torch.bfloat16,
                "Wrong logical hidden states",
            )
            self.last = torch.cat((hidden[: self.n], hidden[-1:]))
            # Compare C and Z using identical completion payloads and just one host synchronization.
            checked = torch.cat((self.last, mixed.completion)) if "layout" in self.record else self.last
            require(torch.isfinite(checked).all().item(), "Nonfinite decode, append or helper hidden state")
            self.record.update(
                mixed_ms=(time.monotonic_ns() - self.model_start) / 1e6,
                committed=True,
                **counters(self.channel, self.started),
            )
            return hidden

        with ExitStack() as stack:
            if probe is not None:
                stack.enter_context(probe.installed(self.model))
            for layer in self.model.model.layers:
                handle = layer.self_attn.qkv_proj.register_forward_pre_hook(self.count_queries)
                stack.callback(handle.remove)
            stack.enter_context(temporary_method(self.model, "forward", forward))
            yield
        physical = self.projection_rows()
        require(
            self.last is not None and self.record["counts"] == [physical] * cfg.layers,
            "Unexpected D projection rows in mixed forward",
        )

    @contextmanager
    def sampler(self):
        original = self.model.compute_logits

        def logits(hidden_states, *args, **kwargs):
            # Some runners drop the non-final prefill row before computing logits.
            selected = self.last
            if self.intermediate and len(hidden_states) == self.n and selected is not None:
                selected = selected[: self.n]
            require(
                not self.sampled and selected is not None and torch.equal(selected, hidden_states),
                "Sampler did not select all decode rows and the final append row",
            )
            result = original(hidden_states, *args, **kwargs)
            require(result.ndim == 2 and len(result) == len(selected), "Wrong sampler output rows")
            # Preserve the native logits. Only copy this small greedy trace to the CPU.
            self.record.update(vocab_size=result.shape[-1], top1=result.argmax(dim=-1).cpu().tolist())
            if "g516" in self.record:
                self.record["g516"]["logits_ready_ns"] = time.monotonic_ns()
            if "g53_arm" in self.record:
                from g53_probe import capture_mixed

                capture_mixed(self, result)
            if self.record.get("g4d") or self.record.get("g4e"):
                from g4d_capture import persist

                self.record["append_logits_sha256"] = persist(
                    self.folder.parents[1] / "g4d-values", result[-1], logits=True
                )
            self.sampled = True
            return result

        with temporary_method(self.model, "compute_logits", logits):
            yield

    def verify_reuse(self, req, size, release=None):
        require(
            self.sampled
            and self.record["committed"]
            and req.num_computed_tokens == self.layout.end
            and size == self.layout.block
            and len(prefill_tokens(req)) == self.layout.end + size
            and digest(list(prefill_tokens(req)[: self.layout.end])) == self.record["prompt_sha256"],
            "Expected a reuse of the exact append history after background streams drained",
        )
        if release is not None:
            release(self, req.req_id)
        self.check_commit()
        self.record.update(reuse_request=req.req_id, reuse_hit=req.num_computed_tokens)
        self.finish()

    def check_commit(self):
        if self.split:
            execution.verify_append(self.layers, self.pages, self.written, self.layout)
            self.written = None
            self.record["kv_checked"] = True


class G2Worker(NPUWorker):
    """Test-only opt-in to the engine's mixed append-PCP forward for a single armed session."""

    def _configure(self, folder):
        self._g2_folder = folder
        self._g2_plan = read(folder, "g2")
        self._g21_label = arm_label(folder)
        require(self._g2_plan["mode"] == folder.name and folder.name in ("B1", "C"), "Wrong G2 directory")

    def _warm(self, folder, plan, model, request, metadata):
        state = owner_state(self, plan["model"])
        layers = attention_layers(model, G1)
        pages = layout_checks.check_prime(metadata, layers, G1)
        start = time.monotonic_ns()
        channel = None
        if plan["mode"] == "C":
            ready = read(folder, "ready")
            require(
                ready["helper_model"] and ready["visible"] != state["visible"] and ready["model"] == state["model"],
                "Wrong warm helper",
            )
            message = dict(request=request, model=state["model"], g2_warm=True)
            if self._g21_label:
                message["g21_label"] = self._g21_label
            save(folder / "open.json", message)
            channel = self._g2_stack.enter_context(link(0, plan["port"], wire(G1)))
        signature = warm_owner(channel, layers, pages, G1)
        if channel is not None:
            # The HCCL acknowledgement can arrive just before the helper publishes its digest.
            deadline = time.monotonic() + 30
            while not (folder / "warm_helper.json").is_file():
                if time.monotonic() >= deadline:
                    raise TimeoutError("No helper prefix digest after acknowledgement")
                time.sleep(0.005)
            peer = read(folder, "warm_helper")
            require(
                signature == peer["prefix_sha256"] and request == peer["request"],
                "Warm history does not match the helper",
            )
        self._g2_prefix = pages.clone()
        self._g2_channel = channel
        self._g2_state = state
        save(
            folder / "warm.json",
            dict(
                **state,
                mode=plan["mode"],
                request=request,
                prefix_sha256=signature,
                warm_ms=(time.monotonic_ns() - start) / 1e6,
                **counters(channel),
            ),
        )

    def _watch_prime(self, call, plan, request):
        model = self.model_runner.get_model()
        original = model.forward

        def forward(input_ids, positions, *args, **kwargs):
            result = original(input_ids, positions, *args, **kwargs)
            # The final prime decode just materialized KV for position 8191. Start no background yet.
            if positions.shape == (1,) and positions.item() == G1.prefix - 1:
                self._warm(self._g2_folder, plan, model, request, get_forward_context().attn_metadata)
            return result

        with temporary_method(model, "forward", forward):
            return call()

    def _close_link(self, step, reuse_request=None):
        if reuse_request is not None:
            require(self._g21_label in DEFERRED and self._g2_channel is not None, "No deferred link")
            save(
                step.folder / "release.json",
                dict(label=self._g21_label, request=step.record["request"], reuse_request=reuse_request),
            )
        start = time.monotonic_ns()
        self._g2_stack.close()
        stop = time.monotonic_ns()
        step.record["teardown_ms"] = (stop - start) / 1e6
        if self._g21_label:
            step.record.update(
                teardown_phase="reuse" if reuse_request is not None else "mixed" if step.split else "none",
                teardown_start_ns=start,
                teardown_end_ns=stop,
            )
        self._g2_channel = None
        require(owner_state(self, self._g2_plan["model"]) == self._g2_state, "Default decoder group changed")

    def _forward_mixed(
        self, call, output, folder, plan, *, trace, extra, layout=None, admission=admit, armed_folder=None
    ):
        layout = G1 if layout is None else layout
        armed = read(folder if armed_folder is None else armed_folder, "armed")
        frozen = "g4c_stream" in plan
        if frozen:
            require(type(armed.get("g4c_stream")) is int, "Invalid armed G4C input stream")
        require(all(armed.get(k) == v for k, v in plan.items()), "Armed config changed")
        req, peers = admission(output, armed, layout)
        require(self._g2_state == owner_state(self, plan["model"]), "Owner state changed since prime")
        if extra.pop("g4", False):
            if armed["mode"] == "AUTO":
                if extra.get("g4h"):
                    import g4h_runtime

                    extra["decision"] = g4h_runtime.select(self, output, req, peers, layout)
                    extra.update(g4h_runtime.fields(self._trial, extra["decision"]))
                else:
                    from g4_runtime import select

                    extra["decision"] = select(self, output, req, peers, layout)
                armed = dict(armed, mode=extra["decision"]["mode"])
            extra["g4_label"] = extra.get("g4_candidate", "S") if armed["mode"] == "C" else "B1"
        step = MixedAppend(folder, self.model_runner.get_model(), armed, req, self._g2_state, layout=layout)
        channel = self._g2_channel if step.split else None
        if trace and step.split:
            channel = HotTransfer(channel)
        step.prepare(peers, self._g2_prefix, channel)
        step.record.update(extra)
        if "layout" in extra:
            require(step.split and extra["layout"] in ("C", "Z"), "Invalid PCP layout")
            offset = layout.half // 2 if extra["layout"] == "Z" else layout.half
            step.record["suffix_ids_sha256"] = digest(step.tokens[offset : offset + layout.half])
        probe = None
        if "g4_candidate" in extra:
            from g4r_probe import RecheckProbe

            probe = RecheckProbe(step, self.model_runner, version="g4")
            step.tail = probe.tail
        elif "g34_label" in extra or "g4_label" in extra:
            from g34_probe import MixedProbe

            probe = MixedProbe(step, self.model_runner, version="g4" if "g4_label" in extra else "g34")
            step.tail = probe.tail
        elif "g33_label" in extra:
            from g33_probe import MLPProbe

            probe = MLPProbe(extra["g33_label"], step.split, step.n, layout)
        elif "g32_label" in extra:
            from g32_probe import DecodeProbe

            probe = DecodeProbe(extra["g32_label"], step.split, step.n, layout)
        append_probe = None
        if "row_plan" in extra:
            from g4b_probe import RowProbe

            require(
                step.split and (frozen or (extra.get("accuracy_only") and extra["phase"] == "trace")),
                "Expected split with projection heights",
            )
            if extra.get("g4f"):
                from g4f_probe import TimingProbe

                append_probe = TimingProbe(step.model, layout, step.n, "D", extra, decode=probe)
            elif extra.get("g4e"):
                from g4e_probe import SplitProbe

                append_probe = SplitProbe(step.model, layout, step.n, "D", extra, folder.parents[1], decode=probe)
            else:
                append_probe = RowProbe(
                    step.model, layout, step.n, "D", extra, extra["row_plan"], decode=probe, frozen=frozen
                )
        with step.model_step(probe), step.sampler(), ExitStack() as stack:
            if append_probe is None and "append_arm" in extra and (not frozen or extra["accuracy_only"]):
                from g4a_probe import AppendProbe

                require(extra.get("accuracy_only") and extra["phase"] == "trace", "Unexpected G4A timing trial")
                side = "D" if step.split else "B1"
                append_probe = AppendProbe(step.model, layout, step.n, side, extra["append_arm"])
            if append_probe is not None:
                stack.enter_context(append_probe.installed())
            result = call()
        if append_probe is not None:
            step.record["projection_probe"] = append_probe.finish()
        if probe is not None:
            step.record[probe.version] = probe.finish(step.last, step.layers)
        if trace:
            step.record.update(mixed_start_ns=step.model_start)
            if step.split:
                step.record["broadcasts"] = channel.trace
        self._g2_step = step
        step.channel = None
        return result

    def _mixed(self, call, output, folder, plan):
        label = self._g21_label
        extra = dict(g21_label=label) if label else {}
        result = self._forward_mixed(call, output, folder, plan, trace=bool(label), extra=extra)
        if label not in DEFERRED:
            self._close_link(self._g2_step)
        return result

    def _reuse(self, step, req, size):
        release = self._close_link if self._g21_label in DEFERRED else None
        step.verify_reuse(req, size, release)
        self._g2_done = True

    def _abort(self, **details):
        save(self._g2_root / "skipped.json", details)
        self._g2_stack.__exit__(*sys.exc_info())

    def execute_model(self, scheduler_output, *args, **kwargs):
        def call():
            return super(G2Worker, self).execute_model(scheduler_output, *args, **kwargs)

        if getattr(self, "_g2_done", False):
            return call()
        if not hasattr(self, "_g2_plan"):
            self._g2_root = Path.cwd()
            self._g2_stack = ExitStack()
            self._configure(self._g2_root)
        folder = self._g2_folder
        sizes = scheduler_output.num_scheduled_tokens
        plan = self._g2_plan
        try:
            step = getattr(self, "_g2_step", None)
            if step is not None:
                require(step.sampled, "Another step arrived before synchronous mixed sampling")
                if step.intermediate:
                    return self._mixed(call, scheduler_output, folder, plan)
                if step.tail is not None and step.tail.request in sizes:
                    return step.tail.follow(call, sizes)
                if len(sizes) == 1 and G1.block in sizes.values() and len(scheduler_output.scheduled_new_reqs) == 1:
                    req = scheduler_output.scheduled_new_reqs[0]
                    self._reuse(step, req, sizes[req.req_id])
                    self._g2_step = None
                return call()
            if not hasattr(self, "_g2_prefix"):
                if (folder / "armed.json").exists():
                    raise RuntimeError("No 8192-position prime observed before append")
                if len(sizes) == 1 and 1 in sizes.values():
                    return self._watch_prime(call, plan, next(iter(sizes)))
            elif scheduler_output.scheduled_new_reqs and (folder / "armed.json").is_file():
                return self._mixed(call, scheduler_output, folder, plan)
            return call()
        except Exception as exc:
            self._abort(error=str(exc), scheduled=sizes)
            raise

    def sample_tokens(self, *args, **kwargs):
        step = getattr(self, "_g2_step", None)
        if step is None or step.sampled:
            return super().sample_tokens(*args, **kwargs)
        try:
            with step.sampler():
                result = super().sample_tokens(*args, **kwargs)
            require(step.sampled, "Missing mixed sampler evidence")
            return result
        except Exception as exc:
            self._abort(error=str(exc), stage="sample")
            raise
