# SPDX-License-Identifier: Apache-2.0
"""Replay logical splits on one decoder, with the same native contexts and inputs as G5.5."""

from g1_verify import require
from g5_plan import WAKE_MATCH
from g54_plan import CASES

LAYERS = (0, 1)
PROJECTIONS = ("qkv", "out", "gate", "down")
RULES = "2048:1,4096:1"


def candidates(spec):
    return ["original", "triton", *(f"k{k}" for k in spec["tile_k"])]


def sequence(spec):
    ks = spec["tile_k"]
    require(
        spec.get("g56") is True
        and not spec.get("g57")
        and ks
        and len(ks) == len(set(ks))
        and all(type(k) is int and k in (64, 128, 256) for k in ks),
        "G5.6 requires distinct K blocks from 64,128,256",
    )
    return native_trials(spec)


def native_trials(spec):
    devices = spec["devices"]
    require(
        not any(spec.get(k) for k in ("g51", "g52", "g53", "g54", "g55"))
        and spec["experiment"] == "G5"
        and spec.get("wake_match") == WAKE_MATCH
        and len(devices) == 1
        and spec["owners"] == devices
        and spec["rules"] == RULES
        and spec["lengths"] == [2048, 4096]
        and spec["background"] == 8
        and spec["bg_output"] == 128
        and spec["seed"] == 19886
        and spec["pad_projections"] is False
        and spec.get("linear_backend") == "triton",
        "Projection replay requires one D, pinned inputs and original serving",
    )
    return [
        dict(
            index=i,
            owner=devices[0],
            source=source,
            mode="B1",
            suffix=suffix,
            stream=stream,
            seed=spec["seed"] + source,
            port=spec["link_port"] + i,
            arm="native_replay",
            pad_projections=False,
            replay_width=suffix // 1024,
        )
        for i, (source, suffix, stream) in enumerate(CASES)
    ]
