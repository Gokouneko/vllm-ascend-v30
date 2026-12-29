# SPDX-License-Identifier: Apache-2.0
"""Pinned BF16 layouts for the existing dense experiment and the opt-in Qwen3 MoE run."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

from g1_verify import require


@dataclass(frozen=True)
class Profile:
    architecture: str
    layers: int
    query_heads: int
    kv_heads: int
    hidden: int = 2048
    dim: int = 128

    @property
    def kv_bytes_per_token(self):
        return self.layers * 2 * self.kv_heads * self.dim * 2


DENSE = Profile("Qwen3ForCausalLM", 28, 16, 8)
MOE = Profile("Qwen3MoeForCausalLM", 48, 32, 4)


def profile(spec):
    return MOE if spec.get("g535_moe") is True else DENSE


# https://huggingface.co/Qwen/Qwen3-30B-A3B/blob/main/config.json
EXPECTED = dict(
    model_type="qwen3_moe",
    architectures=[MOE.architecture],
    num_hidden_layers=MOE.layers,
    num_attention_heads=MOE.query_heads,
    num_key_value_heads=MOE.kv_heads,
    hidden_size=MOE.hidden,
    head_dim=MOE.dim,
    num_experts=128,
    num_experts_per_tok=8,
    moe_intermediate_size=768,
    vocab_size=151936,
)
MAX_LEN = 16384
WEIGHT_BYTES = 61_064_245_248


def check_config(cfg, *, max_len=MAX_LEN):
    require(isinstance(cfg, dict), "Expected a Qwen3-30B-A3B config.json object")
    for name, expected in EXPECTED.items():
        require(cfg.get(name) == expected, f"G5.35 expects Qwen3-30B-A3B {name}={expected}, got {cfg.get(name)!r}")
    require(
        cfg.get("dtype", cfg.get("torch_dtype")) in ("bfloat16", "bf16")
        and not cfg.get("quantization_config")
        and not cfg.get("compression_config")
        and not cfg.get("quant_method"),
        "G5.35 requires the unquantized Qwen3-30B-A3B BF16 checkpoint",
    )
    require(
        cfg.get("decoder_sparse_step", 1) == 1
        and not cfg.get("mlp_only_layers")
        and not cfg.get("use_sliding_window")
        and (cfg.get("max_position_embeddings") or 0) >= max_len >= MAX_LEN,
        f"Qwen3 MoE requires full attention for at least {max_len} positions",
    )


def _weight_files(model):
    index = model / "model.safetensors.index.json"
    if index.is_file():
        manifest = json.loads(index.read_bytes())
        names = sorted(set(manifest["weight_map"].values()))
        require(names and all(Path(n).name == n and n.endswith(".safetensors") for n in names), "Invalid shard index")
        weights = [model / name for name in names]
    else:
        weights = [model / "model.safetensors"]
    total = 0
    for path in weights:
        require(path.is_file(), f"Missing Qwen3 model shard {path.name}")
        # Account only for tensor bytes. A large index/header can otherwise hide a truncated final shard.
        with path.open("rb") as f:
            header_size = int.from_bytes(f.read(8), "little")
            remaining = path.stat().st_size - 8 - header_size
            require(0 < header_size <= 100_000_000 and remaining > 0, f"Incomplete BF16 shard {path.name}")
            header = json.loads(f.read(header_size))
        tensors = [value for name, value in header.items() if name != "__metadata__"]
        require(
            tensors and max(t["data_offsets"][1] for t in tensors) == remaining,
            f"Truncated or oversized shard {path.name}",
        )
        require(all(t["dtype"] == "BF16" for t in tensors), f"Expected BF16 tensors in {path.name}")
        total += remaining
    require(total == WEIGHT_BYTES, f"Expected {WEIGHT_BYTES} bytes of Qwen3-30B-A3B BF16 weights, found {total}")
    return len(weights)


def inspect_model(model, *, max_len=MAX_LEN):
    """Check the local model without importing vLLM or loading any weights."""
    model = Path(model)
    raw = (model / "config.json").read_bytes()
    check_config(json.loads(raw), max_len=max_len)
    tok = model / "tokenizer.json"
    require(tok.is_file() and tok.stat().st_size > 0, f"Missing or empty {tok}")
    return dict(
        name="Qwen3-30B-A3B",
        dtype="bfloat16",
        config_sha256=hashlib.sha256(raw).hexdigest(),
        weight_files=_weight_files(model),
        weight_bytes=WEIGHT_BYTES,
        kv_bytes_per_token=MOE.kv_bytes_per_token,
        prefix_bytes=8192 * MOE.kv_bytes_per_token,
        tp=1,
        expert_parallel=False,
        **({"checked_max_len": max_len} if max_len != MAX_LEN else {}),
        **EXPECTED,
    )


def configure_services(commands, utilization, *, max_len=MAX_LEN):
    """Each P/D runs its own complete MoE replica. Only the decoder prefix group spans cards."""
    for cmd, device, _ in commands.values():
        if device is None:
            continue
        for arg, value in (("--tensor-parallel-size", "1"), ("--data-parallel-size", "1"), ("--dtype", "bfloat16")):
            require(cmd[cmd.index(arg) + 1] == value, f"Unexpected G5.35 service {arg}")
        require("--enable-expert-parallel" not in cmd, "G5.35 uses local experts")
        for arg, value in (("--max-model-len", max_len), ("--max-num-seqs", 24)):
            cmd[cmd.index(arg) + 1] = str(value)
        if utilization is not None:
            cmd.extend(["--gpu-memory-utilization", str(utilization)])


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("--max-model-len", type=int, default=MAX_LEN)
    args = parser.parse_args()
    try:
        print(json.dumps(inspect_model(args.model, max_len=args.max_model_len), indent=2))
    except (ValueError, OSError, KeyError, TypeError, IndexError, AttributeError) as exc:
        parser.error(str(exc))
