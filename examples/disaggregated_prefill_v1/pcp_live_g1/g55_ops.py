# SPDX-License-Identifier: Apache-2.0
"""Scope candidate operators to the actual mixed forward of the owner or a helper."""

from contextlib import ExitStack, contextmanager

from g1_split import temporary_method
from g1_verify import require
from g55_linear import make_linear
from g55_plan import MASKS, MODULES


@contextmanager
def operators(model, trial, backend, rows):
    selected = trial["operators"]
    require(selected == list(MASKS[trial["arm"]]), "Unexpected G5.5 operator choice")
    require(not (selected and trial["pad_projections"]), "Do not combine G5.5 replacements with padding")
    counts = dict.fromkeys(MODULES, 0)
    with ExitStack() as stack:
        if selected:
            for index, layer in enumerate(model.model.layers):
                modules = (
                    layer.self_attn.qkv_proj,
                    layer.self_attn.o_proj,
                    layer.mlp.gate_up_proj,
                    layer.mlp.down_proj,
                )
                for key, module in zip(MODULES, modules):
                    if key not in selected:
                        continue

                    def replaced(x, mod=module, field=key, number=index):
                        require(len(x) == rows and counts[field] == number, "Wrong G5.5 layer or local input height")
                        # Only one invocation per layer. Release temporary ND weights before the next projection.
                        result = make_linear(mod, backend)(x)
                        counts[field] += 1
                        return result

                    stack.enter_context(temporary_method(module, "forward", replaced))
        yield dict(backend=backend, operators=selected, rows=rows, counts=counts)
    require(all(counts[name] == len(model.model.layers) for name in selected), "Missing G5.5 operator calls")
