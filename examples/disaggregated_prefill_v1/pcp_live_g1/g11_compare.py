# SPDX-License-Identifier: Apache-2.0
"""Cross-check the replay with independent unsplit and actual two-device forwards."""

from __future__ import annotations

import json

from g1_verify import compare_tensor, require, validate_arm, verify

INPUTS = ("query", "history_key", "history_value", "tail_key", "tail_value")
STAGES = INPUTS + (
    "attention",
    "o_input",
    "o_output",
    "mlp_input",
    "mlp_output",
    "next_qkv_input",
    "next_qkv_output",
)


def load_b1(out):
    """Verify the native session, scheduler evidence and first greedy token."""
    folder = out / "B1"
    rows, summary = validate_arm(folder, json.loads((out / "config.json").read_text()))
    logits = folder / "logits.bin"
    sample = compare_tensor(logits, logits, (summary["worker"]["vocab_size"],), bf16=False)["top1"][0]
    require(sample == rows[1]["output_ids"][0], "B1 logits do not match the first append token")
    return summary


def trace_for(arm, side):
    owner = arm["helper"] if side == "H" and arm["helper"] else arm["worker"]
    data = owner["layer0"][side]
    expected = [s for s in STAGES if side == "H" or not s.startswith("tail_")]
    require(set(data) == set(expected), f"Missing or unknown {side} fingerprints")
    for value in data.values():
        require(len(value) == 64 and len(bytes.fromhex(value)) == 32, f"Invalid {side} fingerprint")
    return data


def add_controls(out, report):
    """The G1 comparison remains strict and separate from the single-device replay verdict."""
    g1 = verify(out)
    report["g1"] = g1
    if g1["status"] == "G1_FAIL":
        report["status"] = "G11_FAIL"
        return
    arms = g1["arms"]
    require(arms["B1"] == report["B1"], "B1 evidence changed during the controls")
    results = {}
    c2 = report["replay"]["capture"]["c2_sha256"]
    for side in ("D", "H"):
        base, repeat, split = (trace_for(arms[name], side) for name in ("B1", "B2", "C"))
        differences = [name for name in STAGES if name in base and base[name] != split[name]]
        same_inputs = not set(differences).intersection(INPUTS)
        results[side] = dict(
            b1_b2_equal=base == repeat,
            b1_c_equal_inputs=same_inputs,
            b1_c_different_stages=differences,
            c2_equals_c_attention=c2[side] == split["attention"],
            attention_equals_o_input=all(x["attention"] == x["o_input"] for x in (base, repeat, split)),
        )
    d, h = (trace_for(arms["C"], s) for s in ("D", "H"))
    history_ok = all(d[k] == h[k] for k in ("history_key", "history_value"))
    report["controls"] = dict(**results, d_h_history_equal=history_ok)
    if not history_ok:
        report["status"] = "G11_FAIL"
    elif g1["comparisons"]["B1_vs_B2"]["status"] != "G1_PASS" or not all(
        x["b1_b2_equal"] and x["attention_equals_o_input"] for x in results.values()
    ):
        report["status"] = "G11_INVALID"
