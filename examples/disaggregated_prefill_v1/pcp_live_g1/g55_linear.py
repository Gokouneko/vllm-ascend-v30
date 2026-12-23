# SPDX-License-Identifier: Apache-2.0
"""Use an installed batch-invariant kernel for one BF16 projection without changing global dispatch."""

from __future__ import annotations

import importlib
from functools import lru_cache
from pathlib import Path

from g1_verify import require


@lru_cache(maxsize=2)
def load_backend(backend):
    """Resolve a direct linear(x, weight[N, K], bias=None) call in the experiment machine's plugin."""
    try:
        if backend == "triton":
            from vllm.triton_utils import HAS_TRITON

            if not HAS_TRITON:
                raise ImportError("vLLM cannot use Triton")
            if Path(__file__).with_name("g55_triton.py").is_file():
                from g55_triton import linear_batch_invariant
            else:
                from vllm_ascend.ops.triton.batch_invariant.matmul import linear_batch_invariant

            return linear_batch_invariant

        if backend == "ascendc":
            import torch

            # The extension registers its own namespace. Never replace aten kernels process-wide.
            importlib.import_module("batch_invariant_ops")
            mm = torch.ops.batch_invariant_ops.npu_mm_batch_invariant

            def linear(x, weight, bias=None):
                result = mm(x, weight.t())
                return result if bias is None else result + bias

            return linear
    except (AttributeError, ImportError, OSError) as exc:
        raise RuntimeError(f"G5.5 {backend} batch-invariant kernel unavailable: {exc}") from exc
    raise ValueError(f"Unknown G5.5 backend {backend!r}")


def _nd(tensor):
    import torch_npu

    require(tensor.device.type == "npu", "G5.5 requires an NPU")
    # contiguous() alone does not unpack private formats, including FRACTAL_NZ variants.
    if int(torch_npu.get_npu_format(tensor)) not in (0, 2):
        tensor = torch_npu.npu_format_cast(tensor, 2)
        require(int(torch_npu.get_npu_format(tensor)) in (0, 2), "G5.5 requires ND storage")
    return tensor.contiguous()


def make_linear(module, backend):
    """Return a temporary TP=1 forward. Converted weights live only as long as this binding."""
    import torch

    require(
        type(module.quant_method).__name__ == "AscendUnquantizedLinearMethod"
        and module.tp_size == 1
        and module.custom_op is None
        and getattr(module, "out_dtype", None) in (None, torch.bfloat16)
        and not getattr(module, "padding_size", 0),
        "G5.5 requires a single-rank unquantized Ascend projection without a custom parallel op",
    )
    w, b = module.weight, module.bias
    require(w.shape == (module.output_size, module.input_size) and w.dtype == torch.bfloat16, "Invalid G5.5 weight")
    if b is not None:
        require(b.shape == (w.shape[0],) and b.device == w.device and b.dtype == w.dtype, "Invalid G5.5 bias")
    linear = backend if callable(backend) else load_backend(backend)
    weight = _nd(w.detach())
    bias = None if b is None or module.skip_bias_add else _nd(b.detach())
    returned_bias = b if module.skip_bias_add else None
    return_bias = module.return_bias

    def forward(x):
        require(
            isinstance(x, torch.Tensor)
            and x.ndim == 2
            and x.shape[1] == weight.shape[1]
            and x.device == weight.device
            and x.dtype == torch.bfloat16,
            "Invalid G5.5 activation",
        )
        y = linear(_nd(x), weight, bias)
        require(
            isinstance(y, torch.Tensor)
            and y.shape == (len(x), weight.shape[0])
            and y.dtype == x.dtype
            and y.device == x.device,
            "Invalid G5.5 projection output",
        )
        return (y, returned_bias) if return_bias else y

    return forward
