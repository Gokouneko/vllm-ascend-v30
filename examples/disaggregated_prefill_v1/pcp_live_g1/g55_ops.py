# SPDX-License-Identifier: Apache-2.0
"""Scope candidate operators to the actual mixed forward of the owner or a helper."""

from contextlib import ExitStack, contextmanager

from g1_split import temporary_method
from g1_verify import require
from g55_linear import make_linear
from g55_plan import MASKS, MODULES


@contextmanager
def operators(model, trial, backend, rows, *, g58=False):
    selected = trial["operators"]
    arm = trial["arm"]
    counts = dict.fromkeys(MODULES, 0)
    receipt = dict(backend=backend, operators=selected, rows=rows, counts=counts)
    gate_backend = backend
    if backend == "original":
        require(
            g58
            and arm in ("native", "split")
            and selected == []
            and trial.get("gate_impl") == "original"
            and trial.get("pad_projections") is False
            and trial.get("projections") == [],
            "G5.20 requires unchanged, unpadded projections",
        )
        receipt["gate_impl"] = "original"
    elif g58:
        from g58_plan import GATES
        from g58_plan import MASKS as G58_MASKS

        require(
            backend == "triton"
            and arm in G58_MASKS
            and selected == list(G58_MASKS[arm])
            and trial.get("gate_impl") == GATES[arm]
            and not trial["pad_projections"],
            "Unexpected G5.8 operator choice",
        )
        receipt["gate_impl"] = GATES[arm]
        if GATES[arm] == "n6144":
            from g57_linear import linear_for

            gate_backend = linear_for("n6144")
    else:
        require(selected == list(MASKS[arm]), "Unexpected G5.5 operator choice")
        require(not (selected and trial["pad_projections"]), "Do not combine G5.5 replacements with padding")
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
                        result = make_linear(mod, gate_backend if field == "gate" else backend)(x)
                        counts[field] += 1
                        return result

                    stack.enter_context(temporary_method(module, "forward", replaced))
        yield receipt
    require(all(counts[name] == len(model.model.layers) for name in selected), "Missing G5.5 operator calls")
