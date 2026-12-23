# SPDX-License-Identifier: Apache-2.0
"""Two no-padding gate implementations with the same QKV, output and down projections."""

from g1_verify import require
from g53_plan import accuracy_trials

# Keep the G5.5 inputs first. Exercise both other owners in the four-device pool.
CASES = ((7, 4096, None), (5, 2048, 0), (4, 4096, None), (6, 2048, None))
GATES = {
    "native": "original",
    "split": "original",
    "native_triton": "triton",
    "triton": "triton",
    "triton_repeat": "triton",
    "native_n6144": "n6144",
    "n6144": "n6144",
    "n6144_repeat": "n6144",
    "native_repeat": "original",
}
MASKS = {arm: () if gate == "original" else ("qkv", "out", "gate") for arm, gate in GATES.items()}


def sequence(spec):
    require(
        spec.get("linear_backend") == "triton" and not spec.get("g56") and not spec.get("g57"),
        "G5.8 requires the Triton QKV and output backend in a live group",
    )
    result = accuracy_trials(spec, CASES, MASKS, "g58")
    for trial in result:
        arm = trial["arm"]
        trial.update(operators=list(MASKS[arm]), projections=[], gate_impl=GATES[arm])
    return result
