# SPDX-License-Identifier: Apache-2.0
"""Independent native Qwen3-1.7B prefill control. No append worker or P/D connector."""

from __future__ import annotations

import hashlib
import json
import random

LENGTHS = (2048, 3072, 4096)
SEED = 19884
STAGES = ("qkv_input", "qkv_output", "o_input", "o_output", "mlp_input", "mlp_output")


def prompt(length):
    rng = random.Random(SEED + length)
    return [rng.randrange(1000, 30000) for _ in range(length)]


def digest(ids):
    return hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest()


def partition(length, pcp, rank):
    if pcp not in (1, 2) or rank not in range(pcp) or length <= 0 or length % (2 * pcp):
        raise ValueError("Invalid native prefill partition")
    width = length // (2 * pcp)
    return [i for chunk in (rank, 2 * pcp - 1 - rank) for i in range(chunk * width, (chunk + 1) * width)]


def settings(model, pcp):
    return dict(
        model=str(model),
        tensor_parallel_size=1,
        prefill_context_parallel_size=pcp,
        decode_context_parallel_size=1,
        distributed_executor_backend="mp",
        worker_extension_cls="native_worker.NativeProbe",
        enforce_eager=True,
        dtype="bfloat16",
        block_size=128,
        max_num_seqs=8,
        max_model_len=8192,
        max_num_batched_tokens=8192,
        enable_prefix_caching=False,
        enable_chunked_prefill=True,
        async_scheduling=False,
        seed=SEED,
        generation_config="vllm",
    )
