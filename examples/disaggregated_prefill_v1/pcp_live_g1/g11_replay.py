# SPDX-License-Identifier: Apache-2.0
"""Replay a captured native paged TND call without modifying vLLM's cache or attention result."""

from __future__ import annotations

import math
import os
import threading
from contextlib import contextmanager

import numpy as np
import torch
from g1_split import G1, temporary_method
from g1_verify import require
from g11_metrics import summarize
from g11_reference import reference
from g11_trace import fingerprint

FIA = "npu_fused_infer_attention_score"


@contextmanager
def intercept(impl, module, callback):
    """Limit the Python dispatch hook to the first backend instance on the serving thread."""
    owner = threading.get_ident()
    original_forward = impl.forward
    observed = False

    def forward(*args, **kwargs):
        nonlocal observed
        if threading.get_ident() != owner:
            return original_forward(*args, **kwargs)
        require(not observed, "Repeated layer 0 forward")
        operator = getattr(module, FIA)
        calls = []

        def record(*op_args, **op_kwargs):
            result = operator(*op_args, **op_kwargs)
            if threading.get_ident() == owner:
                calls.append((op_args, op_kwargs, result))
            return result

        with temporary_method(module, FIA, record):
            out = original_forward(*args, **kwargs)
        require(len(calls) == 1, f"Expected one eager layer 0 FIA call, got {len(calls)}")
        observed = True
        # Call the saved operator only after restoring normal dispatch. Never return a replay row to the model.
        callback(operator, *calls[0])
        return out

    with temporary_method(impl, "forward", forward):
        yield
    require(observed, "Layer 0 Ascend backend was not invoked")


def _validate(params, pages, cfg):
    q, k, v = (params[name] for name in ("query", "key", "value"))
    table, mask = params["block_table"], params["atten_mask"]
    heads = params["num_heads"]
    n = cfg.end // cfg.block
    require(
        params["input_layout"] == "TND"
        and params["block_size"] == cfg.block
        and params["sparse_mode"] == 3
        and params["num_key_value_heads"] == cfg.kv_heads
        and heads > 0
        and heads % cfg.kv_heads == 0
        and math.isfinite(params["scale"])
        and params["scale"] > 0
        and list(params["actual_seq_lengths"]) == [2 * cfg.half]
        and list(params["actual_seq_lengths_kv"]) == [cfg.end],
        "Expected one right-aligned, causal TND append with full history",
    )
    require(
        q.shape == (2 * cfg.half, heads, cfg.dim)
        and k.shape == v.shape
        and k.ndim == 3
        and k.shape[1:] == (cfg.block, cfg.kv_heads * cfg.dim)
        and q.dtype == k.dtype == v.dtype == torch.bfloat16
        and q.device == k.device == v.device == table.device == pages.device,
        "Expected BF16 TND queries and token-major paged K/V on one device",
    )
    require(
        table.ndim == 2 and table.shape[0] == 1 and table.shape[1] >= n and table.dtype == torch.int32,
        "Unexpected FIA block table",
    )
    logical = table[0, :n].cpu().tolist()
    require(
        logical == pages.cpu().tolist() and len(set(logical)) == n and min(logical) > 0 and max(logical) < len(k),
        "FIA logical pages disagree with the scheduler or KV pool",
    )
    require(
        mask is not None
        and mask.device == q.device
        and mask.dtype in (torch.bool, torch.int8, torch.uint8)
        and mask.ndim >= 2
        and mask.shape[-2] == mask.shape[-1]
        and mask.numel() == mask.shape[-1] ** 2,
        "Missing or unsupported compressed causal mask",
    )
    actual = mask.cpu().numpy().reshape(mask.shape[-2:])
    require(np.array_equal(actual, np.triu(np.ones_like(actual), 1)), "Non-causal compressed mask")
    optional = {"pre_tokens", "next_tokens", "inner_precise", "softmax_lse_flag", "sparse_mode", "scale"}
    known = {
        "query",
        "key",
        "value",
        "atten_mask",
        "block_table",
        "input_layout",
        "block_size",
        "actual_seq_lengths",
        "actual_seq_lengths_kv",
        "num_key_value_heads",
        "num_heads",
    }
    extras = [key for key, value in params.items() if key not in known | optional and value is not None]
    require(not extras, f"Unsupported FIA options: {extras}")
    return dict(
        query_shape=list(q.shape),
        query_stride=list(q.stride()),
        query_contiguous=q.is_contiguous(),
        kv_shape=list(k.shape),
        kv_stride=list(k.stride()),
        block_size=cfg.block,
        block_table_width=table.shape[1],
        logical_pages=logical,
        mask_dtype=str(mask.dtype),
        mask_shape=list(mask.shape),
        input_layout="TND",
        dtype=str(q.dtype),
        device=str(q.device),
        kv_heads=cfg.kv_heads,
        query_length=len(q),
        kv_length=cfg.end,
        batch_invariant=os.environ.get("VLLM_BATCH_INVARIANT"),
        torch_version=str(torch.__version__),
        **{name: params[name] for name in optional if name in params},
    )


def _read(result, q):
    require(isinstance(result, (list, tuple)) and len(result) == 2, "Unexpected FIA return signature")
    out = result[0]
    require(out.dtype == q.dtype and out.shape == q.shape and out.device == q.device, "Unexpected FIA output")
    return out.detach().to("cpu", copy=True)


def _logical(params, pages, cfg):
    # Read exactly this request's blocks, never the entire physical KV pool.
    packed = [params[name].index_select(0, pages).contiguous() for name in ("key", "value")]
    logical = torch.stack([t.detach().cpu().reshape(cfg.end, cfg.kv_heads, cfg.dim) for t in packed])
    return packed, logical


def _matrix(op, params, packed, native, cfg):
    q = params["query"]
    table = torch.arange(cfg.end // cfg.block, dtype=torch.int32, device=q.device)[None, :]

    def evaluate(start, length, end, repack):
        query = q.narrow(0, start, length)
        call = dict(params, query=query, actual_seq_lengths=[length], actual_seq_lengths_kv=[end])
        if repack:
            n = end // cfg.block
            call.update(key=packed[0][:n], value=packed[1][:n], block_table=table[:, :n].contiguous())
        return _read(op(**call), query)

    def split(repack):
        left = evaluate(0, cfg.half, cfg.middle, repack)
        right = evaluate(cfg.half, cfg.half, cfg.end, repack)
        return torch.cat((left, right))

    # Repeat A last, after using both original and packed tables, to catch changes during replay.
    return dict(
        native=native,
        A=_read(op(**params), q),
        B=split(False),
        C1=evaluate(0, len(q), cfg.end, True),
        C2=split(True),
        A2=_read(op(**params), q),
    )


def replay(op, args, kwargs, result, pages, observer, *, run_matrix=True, layout=G1):
    """B1 does the matrix and independent FP64 probes. B2 only fingerprints the native forward."""
    names = ("query", "key", "value")
    require(len(args) <= 3 and not set(names[: len(args)]) & kwargs.keys(), "Unsupported FIA positional arguments")
    params = {**dict(zip(names, args)), **kwargs}
    capture = _validate(params, pages, layout)
    native = _read(result, params["query"])
    query = params["query"].detach().to("cpu", copy=True)
    packed, kv = _logical(params, pages, layout)
    observer(query, kv, native)
    if not run_matrix:
        return None
    outputs = _matrix(op, params, packed, native, layout)
    del packed
    # This is diagnostic work in the live process. Check that the input rows survived intact.
    require(fingerprint(query) == fingerprint(params["query"]), "Replay modified the native query")
    require(fingerprint(native) == fingerprint(result[0]), "Replay modified the original attention result")
    require(fingerprint(kv) == fingerprint(_logical(params, pages, layout)[1]), "Replay modified the native KV")
    require(_validate(params, pages, layout) == capture, "Replay modified the native metadata")
    capture["operator"] = getattr(op, "__name__", type(op).__name__)
    capture["operator_module"] = getattr(op, "__module__", None)
    capture["c2_sha256"] = {side: fingerprint(part) for side, part in zip(("D", "H"), outputs["C2"].split(layout.half))}
    return dict(
        layer=0,
        capture=capture,
        reference=reference(query, kv, outputs, params["scale"], layout),
        **summarize(outputs, layout),
    )
