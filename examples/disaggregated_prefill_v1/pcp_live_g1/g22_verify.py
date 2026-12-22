# SPDX-License-Identifier: Apache-2.0
"""Audit a complete resident G2.2 run or the completed prefix of its trial sequence."""

from __future__ import annotations

import json
import math
from pathlib import Path

from g1_verify import LAYERS, require
from g2_audit import compare_rows, validate_rows
from g2_verify import INVALID, WARM, _arm, _device, _read, _traffic, mixed_traffic
from g21_verify import _trace
from g22_metrics import aggregate, summarize
from g22_plan import cache_salt, trial_dir, trials


def _read_trial(root, trial, config, plan, resident):
    folder = trial_dir(root, trial)
    rows = [json.loads(v) for v in (folder / "requests.jsonl").read_text().splitlines() if v.strip()]
    suffix = trial.get("suffix", 4096)
    turns = validate_rows(rows, config, trial["mode"], suffix=suffix)
    index = trial["index"]
    salt = cache_salt(plan["nonce"], index)
    require(all(r["cache_salt"] == salt for r in rows), "Missing or incorrect trial cache salt")
    arm = _arm(folder, config, rows, turns, resident=resident, suffix=suffix, layout=trial.get("layout"))
    warm, worker, helper = arm["warm"], arm["worker"], arm["helper"]
    require(
        warm["trial_index"] == worker["trial_index"] == index
        and warm["source_request"] == resident["request"]
        and (warm["request"] == resident["request"]) == (index == 0)
        and warm["prefix_sha256"] == worker["prefix_sha256"] == resident["prefix_sha256"]
        and worker["teardown_phase"] == "resident"
        and worker["teardown_ms"] == 0,
        "Wrong trial, prefix or link lifetime",
    )
    append = turns["append"]
    start = worker["mixed_start_ns"]
    require(
        type(start) is int
        and append["send_ns"] <= start
        and start + round(worker["mixed_ms"] * 1e6) <= append["first_ns"],
        "Mixed forward outside append TTFT",
    )
    metrics = summarize(rows)
    metrics.update(
        d_mixed_ms=worker["mixed_ms"],
        d_exchange_ms=worker["exchange_ms"],
        d_warm_ms=warm["warm_ms"],
        h_forward_ms=helper["forward_ms"] if helper else None,
        h_exchange_ms=helper["exchange_ms"] if helper else None,
    )
    summary = dict(
        **trial,
        metrics=metrics,
        step=arm["shadow"][0]["step"],
        decode_lengths=worker["decode_lengths"],
        tokens_before_send=[row["tokens_before_send"] for row in metrics["background"]],
        d_rows=worker["counts"][0],
        h_rows=helper["counts"][0] if helper else 0,
        reuse_hit=worker["reuse_hit"],
        kv_checked=worker["kv_checked"],
    )
    if helper:
        require(
            helper["trial_index"] == index and helper["prefix_sha256"] == resident["prefix_sha256"],
            "H consumed an unexpected trial or prefix",
        )
        summary.update(d_broadcasts=_trace(worker), h_broadcasts=_trace(helper))
    else:
        require("broadcasts" not in worker, "Unexpected B1 communications")
    return turns, arm, summary


def _finish(root, config, arms, last, resident, *, step_size=None):
    first = arms[0]["warm"]
    release = _read(root / "release.json")
    reuse = arms[-1]["worker"]["reuse_request"]
    require(release == dict(request=first["request"], reuse_request=reuse), "Wrong terminal release")
    split = [a for a in arms if a["helper"] is not None]
    # G4J supplies one arm per mixed step. Reuse always names the end of the full logical append.
    traffic = [mixed_traffic(a["worker"]["reuse_hit"] - 8192 if step_size is None else step_size) for a in split]
    expected = tuple(map(sum, zip(WARM, *traffic)))
    info = dict(
        calls=expected[0],
        d_tx_bytes=expected[1],
        d_rx_bytes=expected[2],
        splits=len(split),
        prefix_transfers=1,
        prefix_sha256=resident["prefix_sha256"],
        h_rehearsal_ms=resident["rehearsal_ms"],
        h_warm_ms=resident["warm_ms"],
    )
    for name, key, device, warm in (
        ("d", "worker", config["d_device"], first),
        ("h", "helper", config["helper_device"], resident),
    ):
        total = _read(root / f"{key}.json")
        _device(warm, total, config["model"], device)
        _traffic(total, expected if name == "d" else (expected[0], expected[2], expected[1]), "teardown_ms")
        begin, end = total["teardown_start_ns"], total["teardown_end_ns"]
        require(
            type(begin) is type(end) is int
            and last["reuse"]["send_ns"] <= begin <= end
            and (name == "h" or end <= last["reuse"]["first_ns"])
            and math.isclose((end - begin) / 1e6, total["teardown_ms"], abs_tol=1e-6)
            and total["prefix_sha256"] == resident["prefix_sha256"]
            and total["request"] == first["request"]
            and total["release_request"] == reuse,
            "Wrong release identity or link closed outside final reuse",
        )
        elapsed = warm["exchange_ms"] + sum(a[key]["exchange_ms"] for a in split)
        require(math.isclose(total["exchange_ms"], elapsed, abs_tol=0.001), "Inconsistent link exchange totals")
        info[f"{name}_teardown_ms"] = total["teardown_ms"]
        info[f"{name}_pid"] = total["pid"]
    return info


def _check_plan(config, plan, resident, *, rehearsal_half=2048):
    dimensions = ("lengths", "backgrounds") if plan.get("g3") else ("background",)
    require(
        plan["model"] == config["model"]
        and plan["port"] == config["link_port"]
        and plan["pairs"] == config["pairs"]
        and all(plan[k] == config[k] for k in dimensions)
        and isinstance(plan["nonce"], str)
        and len(plan["nonce"]) == 32
        and resident["rehearsal_counts"] == [rehearsal_half] * LAYERS
        and 0 < resident["rehearsal_ms"] <= resident["warm_ms"],
        "Invalid resident configuration or helper rehearsal",
    )


def verify(out: Path, completed=None):
    """Only fully checked, non-overlapping trials with matching outputs can contribute paired differences."""
    root = out / "C"
    report = dict(status="G22_FAIL", errors={}, trials=[], mismatches=[], paired=None)
    key = "config"
    try:
        plan, config = _read(root / "g22.json"), _read(out / "config.json")
        sequence = trials(plan["pairs"])
        resident = _read(root / "warm_helper.json")
        _check_plan(config, plan, resident)
        if completed is not None:
            require(type(completed) is int and 0 < completed <= len(sequence), "Invalid completed trial count")
        arms, sessions = [], set()
        prior_done = previous_step = -1
        for trial in sequence[:completed]:
            key = str(trial["index"])
            turns, arm, summary = _read_trial(root, trial, config, plan, resident)
            session = turns["prime"]["session"]
            require(
                session not in sessions and turns["prime"]["send_ns"] >= prior_done and summary["step"] > previous_step,
                "Repeated session, overlapping clients or non-increasing scheduler step",
            )
            sessions.add(session)
            prior_done, previous_step = turns["reuse"]["done_ns"], arm["shadow"][1]["step"]
            if not arms:
                reference = turns
            else:
                _device(arms[0]["worker"], arm["worker"], config["model"], config["d_device"])
                require(arm["worker"]["vocab_size"] == arms[0]["worker"]["vocab_size"], "Vocabulary changed")
                changes = compare_rows(reference, turns)["mismatches"]
                for change in changes:
                    # The G2 comparator labels its arguments B1/C. Here the reference is always calibration C.
                    report["mismatches"].append(
                        dict(
                            index=trial["index"],
                            turn=change["turn"],
                            stream=change["index"],
                            field=change["field"],
                            position=change["position"],
                        )
                    )
            arms.append(arm)
            report["trials"].append(summary)
        if completed is not None:
            report["status"] = "G22_PARTIAL"
        else:
            key = "lifetime"
            report["link"] = _finish(root, config, arms, turns, resident)
            if report["mismatches"]:
                report["status"] = "G22_REVIEW"
            else:
                key = "pairs"
                report["paired"] = aggregate(report["trials"])
                report["status"] = "G22_PASS"
    except INVALID as exc:
        report["errors"][key] = str(exc)
    for trial in report["trials"]:
        # Raw per-stream evidence stays on the host. Keep the exported report compact.
        trial["metrics"].pop("background", None)
    return report
