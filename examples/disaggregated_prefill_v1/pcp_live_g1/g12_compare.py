# SPDX-License-Identifier: Apache-2.0
"""Verify G1.2 replay evidence and correlate it with the two real split workers."""

from __future__ import annotations

import json

from g1_verify import require, verify
from g11_compare import STAGES, load_b1, trace_for

PAIRS = ("native_vs_A", "A_vs_A2", "A_vs_B", "A_vs_C", "A_vs_D", "B_vs_C", "B_vs_D", "C_vs_D")


def _digest(value):
    require(isinstance(value, str) and len(value) == 64 and len(bytes.fromhex(value)) == 32, "Invalid projection hash")
    return value


def _metadata(owner, n):
    meta = owner["projection"]
    require(
        meta["weight"]["shape"] == [2048, 2048] and meta["weight"]["dtype"] == "torch.bfloat16",
        "Unexpected projection weight",
    )
    for field in ("input", "output"):
        require(
            meta[field]["shape"] == [n, 2048] and meta[field]["dtype"] == "torch.bfloat16",
            f"Invalid native projection {field}",
        )
    _digest(meta["weight_sha256"])
    if meta["bias_sha256"] is not None:
        _digest(meta["bias_sha256"])
    return meta


def baseline(out):
    summary = load_b1(out)
    w = summary["worker"]
    replay = json.loads((out / "B1" / "projection.json").read_text())
    require(
        replay["request"] == w["request"]
        and replay["prompt_sha256"] == w["prompt_sha256"]
        and replay["layer"] == 0
        and replay["capture"] == _metadata(w, 4096),
        "Projection is not the recorded B1 layer 0 append",
    )
    for name, lengths in dict(A=[4096], B=[2048, 2048], C=[2048, 2048], D=[4096, 4096], A2=[4096]).items():
        tensors = replay["replay_inputs"][name]
        require([t["shape"] for t in tensors] == [[n, 2048] for n in lengths], f"Incomplete replay {name}")
        if name == "C":
            require(all(t["offset"] == 0 and t["contiguous"] for t in tensors), "Expected independent dense inputs")
    positions = {item["abs_position"] for item in replay["reference"]}
    require({8192, 8195, 10239, 10240, 12287} <= positions, "Missing FP64 projection checks")
    changed = set()
    for side in ("D", "H"):
        trace = trace_for(summary, side)
        hashes = replay["output_sha256"]
        require(
            replay["findings"][side]
            and replay["input_sha256"][side] == trace["o_input"]
            and hashes["native"][side] == trace["o_output"],
            "Projection hook and native trace disagree",
        )
        for pair in PAIRS:
            left, right = pair.split("_vs_")
            different = _digest(hashes[left][side]) != _digest(hashes[right][side])
            count = replay["comparisons"][pair][side]["different_values"]
            require(
                type(count) is int and 0 <= count <= 2048 * 2048 and bool(count) == different,
                f"Invalid projection difference count in {pair}/{side}",
            )
            if different:
                changed.add(pair)
    status = "G12_INVALID" if changed.intersection(PAIRS[:2]) else "G12_DIFF" if changed else "G12_MATCH"
    require(status == replay["status"], "Projection status contradicts hashes")
    return dict(status=status, B1=summary, replay=replay)


def add_controls(out, report):
    g1 = verify(out)
    report["g1"] = g1
    if g1["status"] == "G1_FAIL":
        report["status"] = "G12_FAIL"
        return
    arms = g1["arms"]
    require(arms["B1"] == report["B1"], "B1 changed during control runs")
    first, repeat = (_metadata(arms[name]["worker"], 4096) for name in ("B1", "B2"))
    replay = report["replay"]
    checks = {}
    stable = g1["comparisons"]["B1_vs_B2"]["status"] == "G1_PASS"
    history = [trace_for(arms["C"], side) for side in ("D", "H")]
    history_ok = all(history[0][k] == history[1][k] for k in ("history_key", "history_value"))
    for side, owner in (("D", "worker"), ("H", "helper")):
        actual = _metadata(arms["C"][owner], 2048)
        base, again, real = (trace_for(arms[name], side) for name in ("B1", "B2", "C"))
        matching = {name: value[side] == real["o_output"] for name, value in replay["output_sha256"].items()}
        same_parameters = all(first[k] == repeat[k] == actual[k] for k in ("weight_sha256", "bias_sha256"))
        same_path = all(
            first[k] == repeat[k] == actual[k] for k in ("module", "forward", "quant_method", "batch_invariant")
        )
        same_input = base["o_input"] == again["o_input"] == real["o_input"]
        stable &= base == again and same_input and same_parameters and same_path
        checks[side] = dict(
            b1_b2_equal=base == again,
            same_parameters=same_parameters,
            same_module_path=same_path,
            same_input=same_input,
            matches_real_output=matching,
            b1_c_different_stages=[k for k in STAGES if k in base and base[k] != real[k]],
        )
    if not history_ok:
        report["status"] = "G12_FAIL"
    elif not stable:
        report["status"] = "G12_INVALID"
    for side, check in checks.items():
        match = check["matches_real_output"]
        check["row_count_evidence"] = (
            report["status"] == "G12_DIFF"
            and not match["A"]
            and match["B"]
            and match["C"]
            and replay["comparisons"]["A_vs_B"][side]["max_abs"] > 0
            and replay["comparisons"]["A_vs_D"][side]["different_values"] == 0
        )
    report["controls"] = dict(**checks, d_h_history_equal=history_ok)
