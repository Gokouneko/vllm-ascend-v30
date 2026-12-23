# SPDX-License-Identifier: Apache-2.0
"""Capture effective layer-zero rows before QKV, after QKV and immediately before attention."""

from __future__ import annotations

from contextlib import ExitStack, contextmanager

from g1_verify import require

FIELDS = ("qkv_in", "qkv_out", "k", "v")


def _geometry(width, background):
    require(type(width) is int and width in (2, 4), "Invalid G5.4 target width")
    require(type(background) is int and background > 0, "Invalid G5.4 decode count")


class _Probe:
    def __init__(self, route, rank, background, width):
        _geometry(width, background)
        require(
            route.width in (1, width)
            and type(rank) is int
            and 0 <= rank < route.width
            and route.tokens > 0
            and route.tokens % width == 0
            and route.shard * route.width == route.tokens,
            "Unexpected G5.4 rank or shard geometry",
        )
        self.rank, self.width = rank, route.width
        self.background = background if rank == 0 else 0
        self.rows = self.background + route.shard
        self.shard = route.tokens // width
        self.values = {}
        self.receipt = None

    def capture(self, key, value):
        import torch

        require(
            key not in self.values
            and isinstance(value, torch.Tensor)
            and value.dtype == torch.bfloat16
            and value.ndim in (2, 3)
            and len(value) == self.rows
            and value.numel() > 0,
            f"Invalid or duplicate G5.4 layer-zero {key}",
        )
        # The projection result may be split into views and modified in place by Q/K normalization or RoPE.
        self.values[key] = value.detach().clone()

    def before_projection(self, module, args):
        self.capture("qkv_in", args[0])

    def after_projection(self, module, args, result):
        self.capture("qkv_out", result[0] if isinstance(result, tuple) else result)

    def before_attention(self, module, args):
        require(len(args) >= 3, "Missing layer-zero K/V attention inputs")
        self.capture("k", args[1])
        self.capture("v", args[2])

    def result(self):
        # Delay host transfers until the group has completed its collectives.
        from g11_trace import fingerprint

        if self.receipt is None:
            require(self.values.keys() == set(FIELDS), "Incomplete G5.4 layer-zero capture")
            values = {k: x.cpu() for k, x in self.values.items()}
            self.values.clear()

            def row(start, size):
                return {k: fingerprint(x[start : start + size]) for k, x in values.items()}

            self.receipt = dict(
                rank=self.rank,
                width=self.width,
                shards=[row(i, self.shard) for i in range(self.background, self.rows, self.shard)],
                decode=[row(i, 1) for i in range(self.background)],
            )
        return self.receipt


@contextmanager
def layer_zero(model, route, rank, background, width):
    """Module hooks see local rows even when a nested forward temporarily pads the projection."""
    probe = _Probe(route, rank, background, width)
    attn = model.model.layers[0].self_attn
    with ExitStack() as stack:
        stack.callback(attn.qkv_proj.register_forward_pre_hook(probe.before_projection).remove)
        stack.callback(attn.qkv_proj.register_forward_hook(probe.after_projection).remove)
        stack.callback(attn.attn.register_forward_pre_hook(probe.before_attention).remove)
        yield probe


def _check(record, rank, actual, width, background):
    require(
        isinstance(record, dict)
        and set(record) == {"rank", "width", "shards", "decode"}
        and type(record["rank"]) is int
        and record["rank"] == rank
        and type(record["width"]) is int
        and record["width"] == actual,
        "Wrong G5.4 layer-zero rank or width",
    )
    for name, count in (("shards", width if actual == 1 else 1), ("decode", background if rank == 0 else 0)):
        rows = record[name]
        require(isinstance(rows, list) and len(rows) == count, f"Wrong layer-zero {name} count")
        for row in rows:
            require(
                isinstance(row, dict)
                and row.keys() == set(FIELDS)
                and all(isinstance(v, str) and len(v) == 64 and bytes.fromhex(v).hex() == v for v in row.values()),
                "Invalid G5.4 layer-zero fingerprints",
            )


def compare(reference, participants, width, background):
    """Compare logical shard order and physical decode slots. Only the owner carries decode rows."""
    _geometry(width, background)
    return compare_runs([reference], participants, width, background)


def compare_runs(left, participants, width, background):
    """Compare two independently validated groups, including a split reference for repeat checks."""
    _geometry(width, background)
    for group in (left, participants):
        require(isinstance(group, (list, tuple)) and len(group) in (1, width), "Missing G5.4 participants")
        for rank, receipt in enumerate(group):
            _check(receipt, rank, len(group), width, background)
    reference = dict(shards=[row for part in left for row in part["shards"]], decode=left[0]["decode"])
    return {
        name: [{key: a[key] == b[key] for key in FIELDS} for a, b in zip(reference[name], rows)]
        for name, rows in (
            ("shards", [row for part in participants for row in part["shards"]]),
            ("decode", participants[0]["decode"]),
        )
    }
