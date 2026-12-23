# SPDX-License-Identifier: Apache-2.0
"""Isolate row placement, column cuts and FP32 reduction on the same native BF16 projections."""

import hashlib

import numpy as np
import torch
from g1_verify import require
from g55_linear import _nd, make_linear
from g56_plan import LAYERS
from g56_probe import _bits, _delta, _matrices, _output
from g57_linear import linear_for
from g57_plan import PROJECTIONS, SHIFT, candidates
from g57_reference import compare_reference


def _shifted(forward, x):
    # Keep M and all values fixed. Move the rows and undo the permutation on output.
    shifted = torch.cat((x[-SHIFT:], x[:-SHIFT]), dim=0)
    y = _bits(_output(forward(shifted), len(x)))
    return np.roll(y, -SHIFT, axis=0)


def _bins(a, b):
    """Number of differing BF16 patterns in each 256-row by 512-column region."""
    return np.add.reduceat(
        np.add.reduceat(a != b, np.arange(0, len(a), 256), axis=0),
        np.arange(0, a.shape[1], 512),
        axis=1,
    ).tolist()


def _project(module, x, y, background, width, key, split_k):
    require(module.bias is None, "G5.7 requires bias-free projections")
    original = _bits(y)
    methods, rotated, equal_splits = {}, {}, {}
    fmt = None
    if module.weight.device.type == "npu":
        import torch_npu

        fmt = int(torch_npu.get_npu_format(module.weight))
    baseline = None
    for name in candidates(key, split_k):
        if name == "original":
            forward = module.forward
        else:
            forward = make_linear(module, "triton" if name == "triton" else linear_for(name))
        full, local, repeat = _matrices(forward, x, background, width)
        # Export only the groups of bitwise-equal outputs, never the underlying hashes.
        equal_splits.setdefault(hashlib.sha256(local).digest(), []).append(name)
        methods[name] = dict(
            native_vs_full=_delta(original, full, background, width),
            native_vs_split=_delta(original, local, background, width),
            full_vs_split=_delta(full, local, background, width),
            split_vs_repeat=_delta(local, repeat, background, width),
        )
        if name in ("original", "triton"):
            shifted = _shifted(forward, x)
            rotated[name] = _delta(full, shifted, background, width)
            del shifted
        if name == "triton":
            baseline = full
        del forward, full, local, repeat
    weight = _bits(_nd(module.weight.detach()))
    reference = compare_reference(_bits(_nd(x)), weight, original, baseline)
    return dict(
        k=x.shape[1],
        n=y.shape[1],
        comparisons=methods,
        weight_format=fmt,
        equal_split_groups=list(equal_splits.values()),
        full_vs_unshifted=rotated,
        reference=reference,
        native_vs_triton_bins=_bins(original, baseline),
    )


@torch.inference_mode()
def replay(snapshot, background, trial, spec):
    width = trial["replay_width"]
    require(
        trial["mode"] == "B1"
        and snapshot.rows == background + trial["suffix"]
        and background == 8
        and trial["suffix"] == width * SHIFT
        and width in (2, 4)
        and set(snapshot.samples) == {(i, k) for i in LAYERS for k in PROJECTIONS},
        "Incomplete G5.7 capture or wrong geometry",
    )
    layers = []
    for i in LAYERS:
        results = {}
        for key in PROJECTIONS:
            module, x, y = snapshot.samples.pop((i, key))
            results[key] = _project(module, x, y, background, width, key, not spec["no_split_k"])
        layers.append(dict(layer=i, projections=results))
    return dict(rows=snapshot.rows, replay_width=width, shift=SHIFT, layers=layers)
