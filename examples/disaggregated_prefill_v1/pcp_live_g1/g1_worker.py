# SPDX-License-Identifier: Apache-2.0
"""Scoped D worker for one synchronous PR #19884 append. All other steps run unchanged."""

from __future__ import annotations

import hashlib
import json
import os
from contextlib import ExitStack, contextmanager
from pathlib import Path

import torch
import torch.distributed as dist
from g1_link import link
from g1_split import G1, SplitLayers, attention_layers, cache_pair, check_pages, commit, gather, temporary_method
from g1_verify import digest
from vllm.forward_context import get_forward_context

from vllm_ascend.ops.rotary_embedding import update_cos_sin
from vllm_ascend.worker.worker import NPUWorker


def save(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2) + "\n")
    tmp.replace(path)


def prefill_tokens(req):
    # MRv2 may serialize the complete prefill independently of prompt_token_ids.
    ids = getattr(req, "prefill_token_ids", None)
    return ids if ids is not None else getattr(req, "prompt_token_ids", None)


def request_for_step(output, armed):
    """Accept exactly the prompt recorded by the local client, with a full scheduler allocation."""
    sizes = output.num_scheduled_tokens
    if (
        len(sizes) != 1
        or output.total_num_scheduled_tokens != 4096
        or len(output.scheduled_new_reqs) != 1
        or output.scheduled_spec_decode_tokens
    ):
        return None
    req = output.scheduled_new_reqs[0]
    prompt = prefill_tokens(req)
    if (
        sizes.get(req.req_id) != 4096
        or req.num_computed_tokens != 8192
        or prompt is None
        or len(prompt) != 12288
        or getattr(getattr(req, "sampling_params", None), "prompt_logprobs", None) is not None
        or digest(list(prompt)) != armed["prompt_sha256"]
    ):
        return None
    return req


def owner_state(worker, model_path):
    cfg = worker.vllm_config
    pc = cfg.parallel_config
    kv = cfg.kv_transfer_config
    if not (
        dist.is_initialized()
        and dist.get_world_size() == 1
        and dist.get_rank() == 0
        and pc.tensor_parallel_size == pc.data_parallel_size == pc.prefill_context_parallel_size == 1
        and (cfg.model_config.enforce_eager or getattr(worker, "_g536_decode_only", False) is True)
        and cfg.model_config.dtype == torch.bfloat16
        and cfg.speculative_config is None
        and not cfg.scheduler_config.async_scheduling
        and kv.kv_role == "kv_consumer"
        and kv.kv_connector == "MooncakeConnectorV1"
        and Path(cfg.model_config.model).resolve() == Path(model_path).resolve()
    ):
        raise RuntimeError("G1 needs the G0 single-rank, synchronous BF16 Mooncake consumer")
    return dict(
        pid=os.getpid(),
        visible=os.environ["ASCEND_RT_VISIBLE_DEVICES"],
        group_id=id(dist.group.WORLD),
        model=str(Path(model_path).resolve()),
    )


def snapshot(folder, layers, pages, layout):
    # Dump the real post-forward cache, never the staging buffers. Read it back in
    # logical token order so different physical page allocations are comparable.
    prefix_hash = hashlib.sha256()
    n = layout.prefix // layout.block
    for index, layer in enumerate(layers):
        pair = cache_pair(layer, layout)
        prefix = gather(pair, pages[:n]).cpu().view(torch.int16).numpy()
        prefix_hash.update(prefix)
        suffix = gather(pair, pages[n:]).cpu().view(torch.int16).numpy()
        suffix.tofile(folder / f"layer-{index:02d}.bin")
    return prefix_hash.hexdigest()


class Append:
    """Preserve vLLM's 4096 logical positions and its original sampler for the single selected row."""

    observer = None
    trace_projection = False
    architecture = "Qwen3ForCausalLM"

    def __init__(self, folder, model, armed, request, state, layout=G1):
        self.folder = folder
        self.model = model
        self.layout = layout
        self.layers = attention_layers(model, layout)
        self.armed = armed
        self.split = armed["mode"] == "C"
        self.tokens = list(prefill_tokens(request)[-2 * layout.half :])
        self.last = None
        self.sampled = False
        self.record = dict(
            **state,
            mode=armed["mode"],
            request=request.req_id,
            scheduled=len(self.tokens),
            prompt_sha256=armed["prompt_sha256"],
            suffix_ids_sha256=digest(self.tokens[self.layout.half :]),
            counts=[],
            committed=False,
            tx_bytes=0,
            rx_bytes=0,
        )
        if type(model).__name__ != self.architecture or any(
            type(m.impl).__name__ != "AscendAttentionBackendImpl" or getattr(m.impl, "use_bnsd_kv_cache", False)
            for m in self.layers
        ):
            raise RuntimeError(f"Expected {self.architecture} with the G0 Ascend attention layout")

    def split_forward(self, forward, ids, positions, pages, slots, args, kwargs):
        ready = json.loads((self.folder / "ready.json").read_text())
        if (
            ready["model"] != self.record["model"]
            or ready["visible"] == self.record["visible"]
            or not ready["helper_model"]
        ):
            raise RuntimeError("Helper is not an independent copy of this model")
        save(
            self.folder / "open.json",
            dict(
                request=self.record["request"],
                model=self.record["model"],
                prompt_sha256=self.record["prompt_sha256"],
                token_sha256=self.record["suffix_ids_sha256"],
                **({"trace_layer0": True} if self.observer is not None else {}),
                **({"trace_projection": True} if self.trace_projection else {}),
            ),
        )
        with link(0, self.armed["port"]) as transfer:
            transfer(0, (self.layout.half,), ids[self.layout.half :].to(torch.int64))
            split = SplitLayers(transfer, pages, self.layout, observer=self.observer)
            try:
                update_cos_sin(positions[: self.layout.half])
                with split.installed(self.layers):
                    first = forward(ids[: self.layout.half], positions[: self.layout.half], *args, **kwargs)
            finally:
                update_cos_sin(positions)
            if first.shape != (self.layout.half, self.layout.hidden) or first.dtype != torch.bfloat16:
                raise RuntimeError("Unexpected D hidden states")
            last = transfer(1, (1, self.layout.hidden))
        self.record.update(
            tx_bytes=transfer.tx_bytes,
            rx_bytes=transfer.rx_bytes,
            exchange_ms=transfer.exchange_ms,
            calls=transfer.calls,
        )
        if not torch.isfinite(last).all().item():
            raise RuntimeError("Nonfinite helper hidden state")
        commit(self.layers, slots, split.staged, pages, self.layout)
        # G1 disables prompt logprobs, pooling, speculative decoding and other consumers
        # of intermediate rows. Only index 4095 can reach the sampler. Check that below.
        logical = first.new_zeros((2 * self.layout.half, self.layout.hidden))
        logical[: self.layout.half].copy_(first)
        logical[-1:].copy_(last)
        return logical

    @contextmanager
    def model_step(self):
        original = self.model.forward

        def forward(input_ids, positions, *args, **kwargs):
            if self.last is not None or input_ids is None or kwargs.get("inputs_embeds") is not None:
                raise RuntimeError("Expected one token-only model invocation")
            if input_ids.cpu().tolist() != self.tokens or positions.cpu().tolist() != list(
                range(self.layout.prefix, self.layout.end)
            ):
                raise RuntimeError("Runner token IDs or absolute positions disagree with the append")
            pages, slots = check_pages(get_forward_context().attn_metadata, self.layers, self.layout)
            if self.split:
                hidden = self.split_forward(original, input_ids, positions, pages, slots, args, kwargs)
            else:
                self.pages = pages
                hidden = original(input_ids, positions, *args, **kwargs)
            if hidden.shape != (2 * self.layout.half, self.layout.hidden):
                raise RuntimeError("Unexpected logical hidden shape")
            self.last = hidden[-1:].clone()
            self.record["prefix_sha256"] = snapshot(self.folder, self.layers, pages, self.layout)
            self.record["committed"] = True
            return hidden

        with ExitStack() as stack:
            # Measure the rows actually entering every projection, independently of the plan.
            for layer in self.model.model.layers:
                handle = layer.self_attn.qkv_proj.register_forward_pre_hook(self.count_queries)
                stack.callback(handle.remove)
            stack.enter_context(temporary_method(self.model, "forward", forward))
            yield
        if (
            self.last is None
            or self.record["counts"] != [self.layout.half if self.split else 2 * self.layout.half] * self.layout.layers
        ):
            raise RuntimeError(f"Missing forward or unexpected physical projection lengths: {self.record['counts']}")

    def count_queries(self, module, inputs):
        self.record["counts"].append(int(inputs[0].shape[0]))

    @contextmanager
    def sampler(self):
        original = self.model.compute_logits

        def compute_logits(hidden_states, *args, **kwargs):
            if self.sampled or self.last is None or not torch.equal(hidden_states, self.last):
                raise RuntimeError("Expected exactly the final normalized hidden row at sampling")
            logits = original(hidden_states, *args, **kwargs)
            if logits.ndim != 2 or logits.shape[0] != 1:
                raise RuntimeError("G1 requires one logits row")
            self.record["vocab_size"] = int(logits.shape[-1])
            logits.detach().float().cpu().numpy().tofile(self.folder / "logits.bin")
            self.sampled = True
            return logits

        with temporary_method(self.model, "compute_logits", compute_logits):
            yield

    def finish(self):
        if not self.sampled or not self.record["committed"]:
            raise RuntimeError("Missing G1 sample or KV commit")
        save(self.folder / "worker.json", self.record)


class G1Worker(NPUWorker):
    """Used only in a fresh, single-session G1 or G1.1 test process."""

    append_cls = Append

    def execute_model(self, scheduler_output, *args, **kwargs):
        original = super().execute_model
        if getattr(self, "_g1_pending", None) is not None:
            raise RuntimeError("A second step arrived before synchronous sampling")
        if getattr(self, "_g1_done", False) or 4096 not in scheduler_output.num_scheduled_tokens.values():
            return original(scheduler_output, *args, **kwargs)
        folder = Path.cwd()
        if not (folder / "armed.json").is_file():
            return original(scheduler_output, *args, **kwargs)
        armed = json.loads((folder / "armed.json").read_text())
        req = request_for_step(scheduler_output, armed)
        if folder.name not in ("B1", "B2", "C") or folder.name != armed["mode"]:
            return original(scheduler_output, *args, **kwargs)
        if req is None:
            save(
                folder / "skipped.json",
                dict(
                    reason="ineligible",
                    scheduled=scheduler_output.num_scheduled_tokens,
                    new_requests=[
                        dict(
                            req_id=r.req_id,
                            computed=r.num_computed_tokens,
                            prefill_len=len(prefill_tokens(r)) if prefill_tokens(r) is not None else None,
                        )
                        for r in scheduler_output.scheduled_new_reqs
                    ],
                ),
            )
            return original(scheduler_output, *args, **kwargs)
        if armed["mode"] == "C" and not (folder / "ready.json").is_file():
            save(folder / "skipped.json", dict(reason="helper not ready"))
            return original(scheduler_output, *args, **kwargs)
        self._g1_done = True
        state = owner_state(self, armed["model"])
        step = self.append_cls(folder, self.model_runner.get_model(), armed, req, state)
        save(folder / "entry.json", step.record)
        with step.model_step(), step.sampler():
            result = original(scheduler_output, *args, **kwargs)
        if owner_state(self, armed["model"]) != state:
            raise RuntimeError("Decoder default group or model changed")
        if step.sampled:
            step.finish()
        else:
            self._g1_pending = step
        return result

    def sample_tokens(self, *args, **kwargs):
        step = getattr(self, "_g1_pending", None)
        if step is None:
            return super().sample_tokens(*args, **kwargs)
        with step.sampler():
            result = super().sample_tokens(*args, **kwargs)
        step.finish()
        self._g1_pending = None
        return result
