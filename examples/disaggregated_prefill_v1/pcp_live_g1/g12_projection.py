# SPDX-License-Identifier: Apache-2.0
"""Replay the bound layer-zero output projection, retaining the original serving result."""

from __future__ import annotations

import os
from contextlib import contextmanager

import torch
from g1_split import G1, temporary_method
from g1_verify import require
from g11_trace import LayerTrace, fingerprint
from g12_metrics import summarize


def _describe(t):
    fmt = None
    if t.device.type == "npu":
        import torch_npu

        fmt = int(torch_npu.get_npu_format(t))
    return dict(
        shape=list(t.shape),
        stride=list(t.stride()),
        offset=t.storage_offset(),
        contiguous=t.is_contiguous(),
        dtype=str(t.dtype),
        device=str(t.device),
        npu_format=fmt,
    )


def _cpu(t):
    return t.detach().to("cpu", copy=True).contiguous()


def _parameters(module, x, width):
    w = module.weight
    b = getattr(module, "bias", None)
    method = getattr(module, "quant_method", None)
    require(
        getattr(module, "tp_size", 1) == 1
        and getattr(module, "custom_op", None) is None
        and (method is None or "Unquantized" in type(method).__name__),
        "G1.2 requires a single-rank unquantized projection without a custom parallel op",
    )
    require(
        w.shape == (width, width) and w.dtype == torch.bfloat16 and w.device == x.device, "Unexpected o_proj weight"
    )
    if b is not None:
        require(
            b.shape == (width,)
            and b.dtype == w.dtype
            and b.device == x.device
            and not getattr(module, "skip_bias_add", False),
            "Unsupported deferred bias or bias layout",
        )
    spec = _describe(w)
    if spec["npu_format"] not in (None, 0, 2):
        # Decode internal layouts (including NZ variants) only on the reference path.
        import torch_npu

        w = torch_npu.npu_format_cast(w.detach(), 2)
    weight, bias = _cpu(w), _cpu(b) if b is not None else None
    metadata = dict(
        module=type(module).__name__,
        forward=module.__class__.forward.__qualname__,
        quant_method=type(method).__name__ if method is not None else None,
        weight=spec,
        weight_sha256=fingerprint(weight),
        bias_sha256=fingerprint(bias) if bias is not None else None,
        batch_invariant=os.environ.get("VLLM_BATCH_INVARIANT"),
    )
    return weight, bias, metadata


def _tensor(result, x):
    if isinstance(result, tuple):
        require(len(result) == 2 and result[1] is None, "Unexpected o_proj auxiliary output")
        result = result[0]
    require(
        result.shape == x.shape and result.dtype == x.dtype and result.device == x.device,
        "Unexpected o_proj output shape, dtype or device",
    )
    return result


def _halves(y, half):
    return {side: fingerprint(t) for side, t in zip(("D", "H"), y.split(half))}


def _matrix(forward, x, native, half):
    inputs = {}

    def run(name, z):
        inputs.setdefault(name, []).append(_describe(z))
        return _cpu(_tensor(forward(z), z))

    def split(name):
        parts = []
        for i, view in enumerate(x.split(half)):
            if name == "B":
                parts.append(run(name, view))
            elif name == "C":
                # contiguous() alone can retain the offset and alias the original allocation.
                parts.append(run(name, view.clone(memory_format=torch.contiguous_format)))
            else:
                padded = torch.zeros_like(x, memory_format=torch.contiguous_format)
                rows = slice(i * half, (i + 1) * half)
                padded[rows].copy_(view)
                parts.append(run(name, padded)[rows])
        return torch.cat(parts)

    outputs = dict(native=native, A=run("A", x), B=split("B"), C=split("C"), D=split("D"), A2=run("A2", x))
    return outputs, inputs


class ProjectionTrace(LayerTrace):
    """Each arm captures metadata. Only B1 executes the extra projection calls."""

    def __init__(self, side, layout=G1, *, run_matrix=False):
        super().__init__(side, layout)
        self.run_matrix = run_matrix
        self.metadata = None
        self.report = None

    @contextmanager
    def projections(self, model):
        module = model.model.layers[0].self_attn.o_proj
        original = module.forward
        cfg = self.layout

        def observed(x):
            require(self.metadata is None, "Unexpected repeated o_proj invocation")
            require(
                x.shape == (cfg.half * len(self.records), cfg.hidden) and x.dtype == torch.bfloat16,
                "Expected unpadded BF16 projection rows",
            )
            weight, bias, parameters = _parameters(module, x, cfg.hidden)
            meta = dict(parameters, input=_describe(x))
            before = _cpu(x) if self.run_matrix else None
            result = original(x)
            y = _tensor(result, x)
            meta["output"] = _describe(y)
            self.metadata = meta
            if self.run_matrix:
                # Bound forward bypasses our outer module hooks, so the real trace is recorded exactly once.
                require(len(self.records) == 2, "Only the full native projection can run the matrix")
                native = _cpu(y)
                outputs, inputs = _matrix(original, x, native, cfg.half)
                require(fingerprint(before) == fingerprint(x), "Projection modified the input")
                require(fingerprint(native) == fingerprint(y), "Projection overwrote the native result")
                require(
                    _parameters(module, x, cfg.hidden)[2] == parameters, "Projection parameters changed during replay"
                )
                self.report = dict(
                    layer=0,
                    capture=meta,
                    replay_inputs=inputs,
                    input_sha256=_halves(before, cfg.half),
                    output_sha256={name: _halves(t, cfg.half) for name, t in outputs.items()},
                    **summarize(outputs, before, weight, bias, cfg),
                )
            return result

        with super().projections(model), temporary_method(module, "forward", observed):
            yield
        require(self.metadata is not None, "Layer 0 output projection was not observed")
