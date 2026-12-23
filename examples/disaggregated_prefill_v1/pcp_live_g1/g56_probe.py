# SPDX-License-Identifier: Apache-2.0
"""Replay four real projections on their own original inputs. No replay output enters the model."""

from __future__ import annotations

from contextlib import ExitStack, contextmanager

import numpy as np
import torch
from g1_verify import require
from g55_linear import make_linear
from g56_plan import LAYERS, PROJECTIONS
from g56_tile import make_tiled


def _output(value, rows):
    if isinstance(value, tuple):
        require(len(value) == 2 and value[1] is None, "Unexpected G5.6 projection auxiliary output")
        value = value[0]
    require(
        isinstance(value, torch.Tensor)
        and value.dtype == torch.bfloat16
        and value.ndim == 2
        and len(value) == rows
        and value.shape[1] > 0,
        "Expected a G5.6 BF16 projection matrix",
    )
    return value


def _bits(tensor):
    words = tensor.detach().cpu().contiguous().view(torch.int16).numpy().view(np.uint16)
    require(not np.any((words & 0x7F80) == 0x7F80), "Non-finite G5.6 projection")
    return words


def _delta(left, right, background, width):
    require(left.shape == right.shape and (len(left) - background) % width == 0, "Mismatched G5.6 matrices")
    different = left != right
    counts = np.count_nonzero(different, axis=1)
    total = int(counts.sum())
    numeric, peak = 0, 0.0
    if total:

        def floats(x):
            return (x[different].astype(np.uint32) << 16).view(np.float32)

        error = np.abs(floats(left) - floats(right))
        numeric, peak = int(np.count_nonzero(error)), float(error.max())
    return dict(
        different=total,
        numeric=numeric,
        max_abs=peak,
        decode=counts[:background].tolist(),
        shards=counts[background:].reshape(width, -1).sum(axis=1).tolist(),
    )


def _matrices(forward, x, background, width):
    shard = (len(x) - background) // width
    sizes = [background + shard] + [shard] * (width - 1)

    def compute(z):
        return _bits(_output(forward(z), len(z)))

    def split():
        # Give each invocation fresh storage at offset zero, as on distinct physical devices.
        return np.concatenate([compute(part.clone()) for part in x.split(sizes)], axis=0)

    full = compute(x.clone())
    return full, split(), split()


def _run(forward, x, reference, background, width):
    full, pieces, repeat = _matrices(forward, x, background, width)
    return dict(
        native_vs_full=_delta(reference, full, background, width),
        native_vs_split=_delta(reference, pieces, background, width),
        full_vs_split=_delta(full, pieces, background, width),
        split_vs_repeat=_delta(pieces, repeat, background, width),
    )


class Snapshot:
    def __init__(self, rows):
        self.rows = rows
        self.samples = {}

    def install(self, stack, model, selected=PROJECTIONS):
        for i in LAYERS:
            layer = model.model.layers[i]
            attn, mlp = layer.self_attn, layer.mlp
            modules = (attn.qkv_proj, attn.o_proj, mlp.gate_up_proj, mlp.down_proj)
            for name, module in zip(PROJECTIONS, modules):
                if name not in selected:
                    continue
                key = (i, name)

                def before(mod, args, key=key):
                    require(key not in self.samples and len(args) == 1, "Invalid G5.6 projection input")
                    self.samples[key] = (mod, _output(args[0], self.rows).detach().clone())

                def after(mod, args, result, key=key):
                    # Q/K normalization can modify views of the projection result immediately.
                    old, x = self.samples[key]
                    require(mod is old, "Wrong G5.6 projection module")
                    self.samples[key] = (mod, x, _output(result, self.rows).detach().clone())

                stack.callback(module.register_forward_pre_hook(before).remove)
                stack.callback(module.register_forward_hook(after).remove)

    @torch.inference_mode()
    def replay(self, background, trial, blocks):
        width = trial["replay_width"]
        require(
            trial["mode"] == "B1"
            and self.rows == background + trial["suffix"]
            and trial["suffix"] == width * 1024
            and width in (2, 4)
            and len(self.samples) == len(LAYERS) * len(PROJECTIONS),
            "Incomplete native projection capture or wrong G5.6 geometry",
        )
        layers = []
        for i in LAYERS:
            results = {}
            for name in PROJECTIONS:
                mod, x, y = self.samples.pop((i, name))
                reference = _bits(y)
                arms = {}
                for arm in ("original", "triton", *blocks):
                    if arm == "original":
                        forward = mod.forward
                    elif arm == "triton":
                        forward = make_linear(mod, "triton")
                    else:
                        forward = make_tiled(mod, arm)
                        arm = f"k{arm}"
                    arms[arm] = _run(forward, x, reference, background, width)
                    del forward
                results[name] = dict(k=x.shape[1], n=y.shape[1], comparisons=arms)
            layers.append(dict(layer=i, projections=results))
        return dict(rows=self.rows, replay_width=width, layers=layers)


@contextmanager
def capture(model, rows, selected=PROJECTIONS):
    snapshot = Snapshot(rows)
    with ExitStack() as stack:
        snapshot.install(stack, model, selected)
        yield snapshot
