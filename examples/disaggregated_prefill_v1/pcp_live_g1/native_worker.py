# SPDX-License-Identifier: Apache-2.0
"""Observe one unmodified native PCP forward between two worker extension RPCs."""

from __future__ import annotations

import hashlib
import json
from contextlib import ExitStack
from pathlib import Path

import torch
from g1_split import G1, attention_layers, cache_pair, gather, temporary_method
from native_plan import STAGES, partition, prompt


def _pages(md, ctx, length, pcp, layout, rank, positions):
    """Read physical pages in prompt order. PCP attention slots are in gather order."""
    blocks = length // layout.block
    table = md.block_tables if ctx is None else ctx.global_block_tables[0]
    ids = table[0, :blocks]
    pages = ids.cpu().tolist()
    if len(set(pages)) != blocks or min(pages) < 1 or length % layout.block:
        raise ValueError("Invalid or repeated physical pages")
    expected = [b * layout.block + i for b in pages for i in range(layout.block)]
    slots = md.slot_mapping.flatten().cpu().tolist()
    rows = length // pcp
    if sorted(slots) != sorted(expected) or slots[rank * rows : (rank + 1) * rows] != [expected[i] for i in positions]:
        raise ValueError("Cache write slots do not cover this prompt")
    if ctx is not None and ctx.global_slot_mappings[0, :length].cpu().tolist() != expected:
        raise ValueError("Global cache slot order disagrees with the block table")
    return ids.to(dtype=torch.long)


def _bf16(t):
    if t.dtype != torch.bfloat16:
        raise ValueError(f"Expected BF16, received {t.dtype}")
    return t.detach().cpu().contiguous().view(torch.int16).numpy().view("uint16")


class Capture:
    def __init__(self, folder, model, pcp, rank, length, layout=G1):
        self.folder = folder
        self.model = model
        self.layout = layout
        self.pcp = pcp
        self.rank = rank
        self.length = length
        self.layers = attention_layers(model, layout)
        self.record = dict(pcp=pcp, rank=rank, length=length, qkv_rows=[], sha256={})
        self.stack = ExitStack()

    def save(self, name, array, *, replicated=False):
        hashes = self.record["sha256"]
        if name in hashes:
            raise ValueError(f"Repeated observation of {name}")
        hashes[name] = hashlib.sha256(array).hexdigest()
        if not replicated or self.rank == 0:
            array.tofile(self.folder / f"{name}.bin")

    def observe_input(self, input_ids, positions, metadata, ctx):
        rows = self.length // self.pcp
        pos = positions.cpu().tolist()
        ids = input_ids.cpu().tolist()
        tokens = prompt(self.length)
        if sorted(pos) != partition(self.length, self.pcp, self.rank) or ids != [tokens[i] for i in pos]:
            raise ValueError("Expected one full native prefill with the planned head-tail positions and token IDs")
        self.record.update(positions=pos, token_ids=ids)
        seen = set()
        pages = None
        for layer in self.layers:
            md = metadata[layer.layer_name]
            if id(md) in seen:
                continue
            seen.add(id(md))
            if (
                md.num_actual_tokens != rows
                or not md.causal
                or bool(getattr(md, "uses_pcp_sharded_layout", False)) != (self.pcp == 2)
                or (self.pcp == 2 and md.pcp_local_num_input_tokens != rows)
            ):
                raise ValueError("Native attention metadata does not match the requested PCP split")
            current = _pages(md, ctx, self.length, self.pcp, self.layout, self.rank, pos)
            if pages is not None and not torch.equal(current, pages):
                raise ValueError("Disagreeing attention block tables")
            pages = current
            self.record.update(sharded=self.pcp == 2, attention=str(md.attn_state), pages=pages.cpu().tolist())
        return pages

    def snapshot(self, pages):
        for index, layer in enumerate(self.layers):
            pair = cache_pair(layer, self.layout)
            if max(self.record["pages"]) >= pair[0].shape[0]:
                raise ValueError("Out-of-range physical block")
            values = gather(pair, pages.to(pair[0].device))
            self.save(f"kv_{index}", _bf16(values), replicated=True)

    def watch(self, module, prefix):
        def before(_mod, args):
            self.save(prefix + "_input", _bf16(args[0]))

        def after(_mod, _args, output):
            self.save(prefix + "_output", _bf16(output[0] if isinstance(output, tuple) else output))

        self.stack.callback(module.register_forward_pre_hook(before).remove)
        self.stack.callback(module.register_forward_hook(after).remove)

    def install(self, context):
        self.folder.mkdir()
        forward = self.model.forward
        logits = self.model.compute_logits

        def observe_forward(input_ids, positions, *args, **kwargs):
            if "positions" in self.record or input_ids is None or kwargs.get("inputs_embeds") is not None:
                raise ValueError("Expected a single prefill invocation")
            pages = self.observe_input(input_ids, positions, *context())
            hidden = forward(input_ids, positions, *args, **kwargs)
            self.snapshot(pages)
            return hidden

        def observe_logits(hidden_states, *args, **kwargs):
            if hidden_states.shape != (1, self.layout.hidden):
                raise ValueError("Expected one restored sampling row")
            self.save("hidden", _bf16(hidden_states), replicated=True)
            result = logits(hidden_states, *args, **kwargs)
            if result.ndim != 2 or result.shape[0] != 1:
                raise ValueError("Expected one full logits vector")
            self.record["vocab_size"] = int(result.shape[1])
            self.save("logits", result.detach().float().cpu().contiguous().numpy(), replicated=True)
            return result

        def count(_module, args):
            self.record["qkv_rows"].append(int(args[0].shape[0]))

        self.stack.enter_context(temporary_method(self.model, "forward", observe_forward))
        self.stack.enter_context(temporary_method(self.model, "compute_logits", observe_logits))
        for layer in self.model.model.layers:
            self.stack.callback(layer.self_attn.qkv_proj.register_forward_pre_hook(count).remove)
        first = self.model.model.layers[0]
        self.watch(first.self_attn.qkv_proj, "qkv")
        self.watch(first.self_attn.o_proj, "o")
        self.watch(first.mlp, "mlp")

    def finish(self):
        self.stack.close()
        expected = {*STAGES, "hidden", "logits", *(f"kv_{i}" for i in range(self.layout.layers))}
        if (
            set(self.record["sha256"]) != expected
            or self.record["qkv_rows"] != [self.length // self.pcp] * self.layout.layers
        ):
            raise ValueError("Incomplete native projection, KV or logits observations")
        (self.folder / "rank.json").write_text(json.dumps(self.record) + "\n")
        return self.rank


class NativeProbe:
    """Installed only on the isolated offline LLM. Leave scheduling, attention and sampling intact."""

    def native_begin(self, folder, pcp, length):
        from vllm.distributed import get_pcp_group
        from vllm.forward_context import get_forward_context

        group = get_pcp_group()
        cfg = self.vllm_config
        parallel = cfg.parallel_config
        runner = self.model_runner
        model = runner.get_model()
        if not (
            group.world_size == parallel.prefill_context_parallel_size == pcp
            and parallel.decode_context_parallel_size == parallel.tensor_parallel_size == 1
            and parallel.pipeline_parallel_size == parallel.data_parallel_size == 1
            and cfg.model_config.enforce_eager
            and cfg.model_config.dtype == torch.bfloat16
            and not cfg.cache_config.enable_prefix_caching
            and not cfg.scheduler_config.async_scheduling
            and cfg.speculative_config is None
            and cfg.kv_transfer_config is None
            and type(model).__name__ == "Qwen3ForCausalLM"
        ):
            raise RuntimeError("Expected single-request native eager BF16 Qwen3 with TP=DCP=1, no connector or caching")
        rank = group.rank_in_group
        capture = Capture(Path(folder) / f"rank{rank}", model, pcp, rank, length)
        capture.record.update(
            lm_head=str(getattr(model.lm_head, "parallel_mode", "unspecified")),
            model=str(Path(cfg.model_config.model).resolve()),
            runner=type(runner).__name__,
        )

        def context():
            state = getattr(runner, "model_state", None)
            return get_forward_context().attn_metadata, getattr(state, "pcp_context", None) if pcp > 1 else None

        try:
            capture.install(context)
        except Exception:
            capture.stack.close()
            raise
        self._native_capture = capture
        return rank

    def native_end(self):
        capture = self._native_capture
        del self._native_capture
        return capture.finish()
