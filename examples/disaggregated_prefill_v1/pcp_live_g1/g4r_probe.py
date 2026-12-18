# SPDX-License-Identifier: Apache-2.0
"""Check projection heights with the live Qwen3 layer inputs only in G4R trace controls."""

from __future__ import annotations

from g1_split import temporary_method
from g1_verify import require
from g2_bootstrap import engine
from g3_trace import _hash_rows
from g4_plan import R_STAGES, REPLAYS
from g11_trace import fingerprint
from g12_projection import _tensor
from g34_plan import heights
from g34_probe import MixedProbe

local_output_projection = engine("projection").local_output_projection


class RecheckProbe(MixedProbe):
    arms = ("B1", "M", "S", "OM", "OS")
    stages = R_STAGES

    def __init__(self, step, runner, *, version):
        super().__init__(step, runner, version=version)
        self.state_digest = fingerprint
        if step.record.get("g4d") or step.record.get("g4e"):
            from functools import partial

            from g4d_capture import persist

            self.state_digest = partial(persist, step.folder.parents[1] / "g4d-values")
        self.o_rows = []
        self.o_height = self.full if self.label in ("OM", "OS") else self.rows
        self.accuracy_only = step.record.get("accuracy_only") is True
        require(not self.accuracy_only or self.tracing, "Append-state capture requires a trace trial")
        if self.tracing and self.label == "B1":
            self.replay = {name: [] for name in REPLAYS}

    def history(self, layers, batch):
        super().history(layers, batch)
        if self.accuracy_only:
            # The runner may reuse its slot buffer. Preserve the validated logical order of both halves.
            require(batch.slots.shape == (self.full,), "Missing append slots")
            self.append_slots = batch.slots[self.n :].to(dtype=self.slots.dtype, copy=True)

    def _append_state(self, last, layers):
        require(last.shape == (self.n + 1, self.cfg.hidden), "Missing final append hidden row")
        state = dict(d_k=[], d_v=[], h_k=[], h_v=[], last_hidden=self.state_digest(last[-1]))
        halves = self.append_slots.split(self.cfg.half)
        for layer in layers:
            # B1 uses the same logical boundary. Materialize only one half of one cache tensor at a time.
            for field, pool in zip(("k", "v"), layer.kv_cache):
                rows = pool.view(-1, self.cfg.kv_heads, self.cfg.dim)
                for side, slots in zip(("d", "h"), halves):
                    state[f"{side}_{field}"].append(self.state_digest(rows.index_select(0, slots)))
        return state

    def _repeat(self, name, original, x):
        # Call the bound forward directly so the parent module's live hooks do not fire.
        value = _tensor(original(x), x)
        self.replay[name].append(value[: self.n].detach().clone())

    def _before_mlp(self, index, original, x):
        # Gate and down hooks ignore these calls while the live MLP count list is still empty.
        head = heights("S", self.n, self.cfg.half)[0]
        self._repeat("repeat_mlp", original, x)
        self._repeat("S", original, x[:head])
        self._repeat("local_mlp", original, x[: self.short])
        self._repeat("decode_mlp", original, x[: self.n])

    def _install_layer(self, stack, i, layer):
        super()._install_layer(stack, i, layer)
        proj = layer.self_attn.o_proj
        original = proj.forward

        def forward(x):
            require(len(self.o_rows) == i and x.shape == (self.rows, self.cfg.hidden), "Wrong o_proj order or shape")
            if self.tracing:
                self._capture(i, "o_in", x)
                if self.label == "B1":
                    self._repeat("repeat_o", original, x)
                    self._repeat("local_o", original, x[: self.short])
            height = self.o_height
            self.o_rows.append(height)
            y = local_output_projection(original, x, height)
            if self.tracing:
                self._capture(i, "o_out", y)
            return y

        stack.enter_context(temporary_method(proj, "forward", forward))
        if not self.tracing:
            return

        def capture(field, value):
            if self.replaying or len(self.counts[i]) != 1:
                return
            if isinstance(value, tuple):
                value = value[0]
            require(len(value) == self.parts[0] and field not in self.trace[i], "Unexpected first MLP block")
            self.trace[i][field] = value[: self.n].detach().clone()

        down = layer.mlp.down_proj
        stack.callback(down.register_forward_pre_hook(lambda _m, args: capture("down_in", args[0])).remove)
        stack.callback(down.register_forward_hook(lambda _m, _args, y: capture("down_out", y)).remove)

    def finish(self, last, layers):
        record = super().finish(last, layers)
        require(len(self.o_rows) == self.cfg.layers, "Incomplete projection counts")
        record["o_rows"] = self.o_rows
        if self.accuracy_only:
            record["append_state"] = self._append_state(last, layers)
        if self.replay:
            require(all(len(v) == self.cfg.layers for v in self.replay.values()), "Incomplete native replays")
            record["replay"] = {k: [_hash_rows(y) for y in values] for k, values in self.replay.items()}
        return record
