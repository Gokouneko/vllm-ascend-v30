# SPDX-License-Identifier: Apache-2.0
"""Launch an isolated vLLM model on H. Only D owns request state and samples."""

from __future__ import annotations

import argparse
import json
import os
import time
from contextlib import nullcontext
from pathlib import Path

from g1_link import link
from g1_verify import digest


def save(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2) + "\n")
    tmp.replace(path)


def worker_state(worker):
    import torch
    import torch.distributed as dist

    cfg = worker.vllm_config
    model = worker.model_runner.get_model()
    pc = cfg.parallel_config
    sizes = (pc.tensor_parallel_size, pc.data_parallel_size, pc.prefill_context_parallel_size, dist.get_world_size())
    if sizes != (1, 1, 1, 1) or dist.get_rank() != 0 or cfg.kv_transfer_config is not None:
        raise RuntimeError("H must have an independent single-rank engine without a KV connector")
    hf = cfg.model_config.hf_text_config
    width = getattr(hf, "head_dim", None) or hf.hidden_size // hf.num_attention_heads
    dimensions = (len(model.model.layers), hf.hidden_size, hf.num_key_value_heads, width)
    if (
        type(model).__name__ != "Qwen3ForCausalLM"
        or cfg.model_config.dtype != torch.bfloat16
        or dimensions != (28, 2048, 8, 128)
    ):
        raise RuntimeError(f"H requires Qwen3-1.7B BF16, found {type(model).__name__} {dimensions}")
    return dict(
        pid=os.getpid(),
        visible=os.environ["ASCEND_RT_VISIBLE_DEVICES"],
        device=torch.npu.current_device(),
        group_id=id(dist.group.WORLD),
        model=str(Path(cfg.model_config.model).resolve()),
        helper_model=True,
    )


def run_forward(worker, request, port):
    import torch
    from g1_split import helper_forward
    from vllm.config import set_current_vllm_config
    from vllm.forward_context import set_forward_context

    from vllm_ascend.ops.rotary_embedding import update_cos_sin

    state = worker_state(worker)
    model = worker.model_runner.get_model()
    observer = None
    if request.get("trace_projection"):
        from g12_projection import ProjectionTrace

        observer = ProjectionTrace("H")
    elif request.get("trace_layer0"):
        from g11_trace import LayerTrace

        observer = LayerTrace("H")
    start = time.monotonic()
    with torch.inference_mode(), link(1, port) as transfer:
        ids = transfer(0, (2048,))
        token_hash = digest(ids.cpu().tolist())
        if request["token_sha256"] != token_hash:
            raise RuntimeError("H received different token IDs from D")
        positions = torch.arange(10240, 12288, dtype=torch.int64, device=ids.device)
        # MRV2 obtains device-specific context through the Ascend platform hook.
        # No vLLM request or scheduler-owned KV slots exist on the helper.
        with (
            set_current_vllm_config(worker.vllm_config),
            set_forward_context(None, worker.vllm_config, num_tokens=2048),
        ):
            update_cos_sin(positions)
            with observer.projections(model) if observer else nullcontext():
                last, counts = helper_forward(model, ids, positions, transfer, observer=observer)
        if counts != [2048] * 28:
            raise RuntimeError(f"Unexpected H query counts {counts}")
        transfer(1, (1, 2048), last)
    if worker_state(worker) != state:
        raise RuntimeError("H changed its default group or model identity")
    return dict(
        **state,
        request=request["request"],
        prompt_sha256=request["prompt_sha256"],
        token_sha256=token_hash,
        counts=counts,
        tx_bytes=transfer.tx_bytes,
        rx_bytes=transfer.rx_bytes,
        calls=transfer.calls,
        exchange_ms=transfer.exchange_ms,
        link_ms=(time.monotonic() - start) * 1000,
        **({"layer0": observer.records} if observer else {}),
        **({"projection": observer.metadata} if request.get("trace_projection") else {}),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--folder", required=True, type=Path)
    parser.add_argument("--port", required=True, type=int)
    args = parser.parse_args()
    folder = args.folder.resolve()
    model_path = args.model.resolve()
    if not (model_path / "config.json").is_file() or not folder.is_dir() or (folder / "open.json").exists():
        parser.error("Expected a local model directory and a fresh C run directory")
    os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"
    from vllm import LLM

    llm = LLM(
        model=str(model_path),
        worker_cls="g1_helper.G1HelperWorker",
        tensor_parallel_size=1,
        dtype="bfloat16",
        enforce_eager=True,
        max_model_len=24576,
        block_size=128,
        max_num_batched_tokens=8192,
        max_num_seqs=1,
        enable_chunked_prefill=True,
        enable_prefix_caching=False,
        gpu_memory_utilization=0.5,
        skip_tokenizer_init=True,
        async_scheduling=False,
    )
    try:
        (ready,) = llm.collective_rpc("g1_ready", timeout=90)
        if ready["model"] != str(model_path) or ready["visible"] != os.environ["ASCEND_RT_VISIBLE_DEVICES"]:
            raise RuntimeError("H worker loaded the wrong model or device")
        save(folder / "ready.json", ready)
        deadline = time.monotonic() + 900
        while not (folder / "open.json").is_file():
            if time.monotonic() >= deadline:
                raise TimeoutError("No G1 D request arrived while H was ready")
            time.sleep(0.05)
        request = json.loads((folder / "open.json").read_text())
        if (
            not request["request"]
            or (not request.get("g2_warm") and (not request["prompt_sha256"] or not request["token_sha256"]))
            or Path(request["model"]).resolve() != model_path
        ):
            raise ValueError("Missing G1 request metadata or mismatched D/H model")
        timeout = max(3600, 45 * request.get("g3_trials", 0)) if request.get("g22") else 600
        (result,) = llm.collective_rpc("g1_forward", args=(request, args.port), timeout=timeout)
        if any(result[k] != v for k, v in ready.items()):
            raise RuntimeError("H worker changed between readiness and execution")
        save(folder / "helper.json", result)
    finally:
        llm.llm_engine.engine_core.shutdown()


if __name__ == "__main__":
    main()
elif __name__ != "__mp_main__":
    # Load the worker only inside the engine, after vLLM's platform bootstrap.
    from vllm_ascend.worker.worker import NPUWorker

    class G1HelperWorker(NPUWorker):
        def g1_ready(self):
            return worker_state(self)

        def g1_forward(self, request, port):
            if request.get("g22"):
                from g22_helper import run_helper

                return run_helper(self, request, port, worker_state)
            if request.get("g2_warm"):
                from g2_transport import run_helper

                return run_helper(self, request, port, worker_state)
            return run_forward(self, request, port)
