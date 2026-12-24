# SPDX-License-Identifier: Apache-2.0
"""Run the selected BF16 backend in a separate process before any PCP participant enters a collective."""

import argparse
import json
from pathlib import Path

from g1_verify import require
from g55_linear import load_backend


def shapes(config):
    hidden, intermediate = config["hidden_size"], config["intermediate_size"]
    heads, kv = config["num_attention_heads"], config["num_key_value_heads"]
    dim = config.get("head_dim") or hidden // heads
    return {
        "qkv": (hidden, (heads + 2 * kv) * dim),
        "out": (heads * dim, hidden),
        "gate": (hidden, 2 * intermediate),
        "down": (intermediate, hidden),
    }


def exercise(linear, config, device, heights=(1024, 1032, 2056, 4104), *, only=None):
    """One-hot rows pick exact columns, including the last row of each non-aligned shape."""
    import torch

    rng = torch.Generator(device="cpu").manual_seed(19886)
    with torch.inference_mode():
        for key, (k, n) in shapes(config).items():
            if only is not None and key != only:
                continue
            w = torch.empty((n, k), dtype=torch.bfloat16).uniform_(-1, 1, generator=rng)
            weight = w.to(device)
            for m in heights:
                print(f"Checking {key} M={m} K={k} N={n}", flush=True)
                indices = torch.arange(m) % k
                x = torch.zeros((m, k), dtype=w.dtype)
                x[torch.arange(m), indices] = 1
                y = linear(x.to(device), weight)
                require(
                    y.shape == (m, n)
                    and y.device == weight.device
                    and y.dtype == w.dtype
                    and torch.equal(y.cpu(), w.t().index_select(0, indices)),
                    f"G5.5 {key} failed the one-hot projection test at M={m}",
                )
                del y


def check_g58(config):
    from g57_linear import N_WIDTHS, linear_for

    require(config["intermediate_size"] == N_WIDTHS["n6144"], "G5.8 needs two 6144-channel gate_up halves")
    linear = load_backend("triton")
    for key in ("qkv", "out", "gate"):
        exercise(linear, config, "npu:0", only=key)
    print("Checking G5.8 gate n6144", flush=True)
    exercise(linear_for("n6144"), config, "npu:0", only="gate")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--linear-backend", choices=("triton", "ascendc", "original"), default="triton")
    variants = parser.add_mutually_exclusive_group()
    variants.add_argument("--tile-k", type=int, nargs="+", choices=(64, 128, 256))
    variants.add_argument("--g57", action="store_true")
    variants.add_argument("--g58", action="store_true")
    parser.add_argument("--no-split-k", action="store_true")
    parser.add_argument("--check-all-gather", action="store_true")
    args = parser.parse_args()
    if args.linear_backend == "original" and (
        not args.check_all_gather or args.tile_k or args.g57 or args.g58 or args.no_split_k
    ):
        parser.error("G5.20 requires --check-all-gather with no replacement kernel options")
    if args.g58 and (args.linear_backend != "triton" or args.no_split_k):
        parser.error("G5.8 requires Triton and does not support split-K flags")
    import torch
    import torch_npu  # noqa: F401
    import vllm.envs as envs

    require(not envs.VLLM_BATCH_INVARIANT, "Disable global batch invariance to preserve the original baseline")
    torch.npu.set_device(0)
    if args.check_all_gather:
        import g517_link

        g517_link.preflight()
        print("G5.17 HcclAllGather symbol and BF16 type resolved", flush=True)
    if args.linear_backend == "original":
        print("G5.20 original projections, no replacement kernels requested", flush=True)
        return
    config = json.loads((args.model / "config.json").read_text())
    if args.g58:
        check_g58(config)
        print("G5.8 preflight passed")
        return
    if args.g57:
        from g57_linear import linear_for
        from g57_plan import PROJECTIONS, candidates

        for key in PROJECTIONS:
            for name in candidates(key, not args.no_split_k)[1:]:
                print(f"Checking G5.7 {key} {name}", flush=True)
                linear = load_backend("triton") if name == "triton" else linear_for(name)
                exercise(linear, config, "npu:0", only=key)
        print("G5.7 preflight passed")
        return
    exercise(load_backend(args.linear_backend), config, "npu:0")
    if args.tile_k:
        from g56_tile import fixed_linear

        for block in args.tile_k:
            print(f"Checking G5.6 fixed K={block}", flush=True)
            exercise(fixed_linear(block), config, "npu:0")
    print(f"{args.linear_backend} preflight passed")


if __name__ == "__main__":
    main()
