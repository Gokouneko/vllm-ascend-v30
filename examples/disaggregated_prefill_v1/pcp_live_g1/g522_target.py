# SPDX-License-Identifier: Apache-2.0
"""Read local checkpoint metadata without importing model or accelerator code."""

from __future__ import annotations

import hashlib
import json
import re
import sys
from importlib import metadata
from pathlib import Path

_LIMIT = 8 * 1024 * 1024
_PACKAGES = ("vllm", "vllm-ascend", "torch", "torch-npu", "mooncake-transfer-engine", "tokenizers", "transformers")
_TOKENIZER = ("tokenizer.json", "tokenizer_config.json", "tokenizer.model", "special_tokens_map.json")
_DIMENSIONS = [
    "vocab_size",
    "max_position_embeddings",
    "hidden_size",
    "intermediate_size",
    "num_hidden_layers",
    "num_attention_heads",
    "num_key_value_heads",
    "head_dim",
    "q_lora_rank",
    "kv_lora_rank",
    "o_lora_rank",
    "o_groups",
    "qk_nope_head_dim",
    "qk_rope_head_dim",
    "v_head_dim",
    "sliding_window",
    "index_n_heads",
    "index_head_dim",
    "index_topk",
    "moe_intermediate_size",
    "n_routed_experts",
    "n_shared_experts",
    "num_experts",
    "num_experts_per_tok",
    "first_k_dense_replace",
    "num_nextn_predict_layers",
    "num_hash_layers",
]
_MODEL = r"deepseek_v4(?:\.?\d+)?(?:_text)?|glm(?:_moe(?:_dsa)?|5(?:_next)?(?:_text)?)|qwen3"
_ARCH = r"(?:DeepseekV4\d*|Glm(?:Moe(?:Dsa)?|5Next)|Qwen3)For(?:CausalLM|ConditionalGeneration)"
_DTYPE = r"(?:torch\.)?(?:auto|bf16|bfloat16|float16|float32|half|fp16|fp32|fp8(?:_e[45]m[23])?|int8)"
_QUANT = r"ascend|modelslim|compressed[-_]tensors|deepseek_v4_fp8|mxfp[48]|fp8|awq|gptq|w\d+a\d+(?:c\d+)?"


def _label(value, pattern):
    # Never publish arbitrary strings, even under a permitted key.
    if value is not None and not isinstance(value, str):
        raise ValueError("Expected a string metadata field")
    return value if value and re.fullmatch(pattern, value, re.IGNORECASE | re.ASCII) else None


def _number(value):
    if value is not None and (type(value) is not int or not 0 <= value < 2**63):
        raise ValueError("Expected a nonnegative integer metadata field")
    return value


def _items(value, convert):
    if value is None:
        return None
    if not isinstance(value, list) or len(value) > 4096:
        raise ValueError("Expected a bounded list metadata field")
    return [convert(x) for x in value]


def _mapping(value):
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise ValueError("Expected an object in checkpoint configuration")
    return value


def _geometry(cfg):
    out = {key: _number(cfg.get(key)) for key in _DIMENSIONS}
    out.update(
        model_type=_label(cfg.get("model_type"), _MODEL),
        architectures=_items(cfg.get("architectures"), lambda x: _label(x, _ARCH)),
        compress_ratios=_items(cfg.get("compress_ratios"), _number),
        indexer_types=_items(cfg.get("indexer_types"), lambda x: _label(x, "full|shared")),
    )
    for key in ("torch_dtype", "dtype", "kv_cache_dtype"):
        out[key] = _label(cfg.get(key), _DTYPE)
    return out


def _quantization(cfg, text):
    top = _mapping(cfg.get("quantization_config"))
    nested = _mapping(text.get("quantization_config"))
    data = nested or top
    return dict(
        quant_method=_label(data.get("quant_method"), _QUANT),
        model_quant_type=_label(data.get("model_quant_type"), r"w\d+a\d+(?:c\d+)?(?:_dynamic|_static)?"),
        fa_quant_type=_label(data.get("fa_quant_type"), r"c\d+"),
        fmt=_label(data.get("fmt"), "e4m3|e5m2"),
        activation_scheme=_label(data.get("activation_scheme"), "static|dynamic"),
        weight_block_size=_items(data.get("weight_block_size"), _number),
        bits=_number(data.get("bits")),
    )


def _version(package):
    # Local build suffixes can contain private host or user identifiers.
    try:
        version = metadata.version(package)
    except (metadata.PackageNotFoundError, OSError):
        return None
    public = version.partition("+")[0] if isinstance(version, str) else None
    return _label(public, r"\d+(?:\.\d+)*(?:(?:a|b|rc|\.post|\.dev)\d+)*")


def inspect_model(model: Path) -> dict:
    """Return allowlisted evidence only, with no model revision or PCP compatibility inferred."""
    path = model / "config.json"
    try:
        if not path.is_file():
            raise ValueError
        with path.open("rb") as handle:
            raw = handle.read(_LIMIT + 1)
        if len(raw) > _LIMIT:
            raise ValueError
        cfg = json.loads(raw.decode("utf-8-sig"))
        if not isinstance(cfg, dict):
            raise ValueError
        files = {name: (model / name).is_file() for name in _TOKENIZER}
        modelslim = (model / "quant_model_description.json").is_file()
    except (OSError, ValueError, RecursionError):
        raise ValueError("Expected a readable UTF-8 config.json object of at most 8 MiB") from None
    text = _mapping(cfg.get("text_config"))
    return dict(
        config_sha256=hashlib.sha256(raw).hexdigest(),
        config=_geometry(cfg),
        text_config=_geometry(text),
        quantization=dict(_quantization(cfg, text), modelslim_file=modelslim),
        tokenizer_files=files,
        versions={"python": ".".join(map(str, sys.version_info[:3])), **{name: _version(name) for name in _PACKAGES}},
    )
