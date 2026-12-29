# SPDX-License-Identifier: Apache-2.0
"""Validate MoE control trials separately from the G5.34 dense-model archive."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import g520_verify
import g534_stats
import g534_verify
from g1_verify import require
from g2_verify import _read
from g513_verify import verify_repeats
from g534_plan import ORDERS
from g535_model import EXPECTED, MOE, WEIGHT_BYTES


def _smoke(cases, label):
    # The small run checks the wire and trajectories. It cannot establish a speedup.
    (case,) = cases
    require(case["background"] == 4 and case["suffix"] == 4096, "Unexpected Qwen3 MoE smoke input")
    issues = {"smoke_only"}
    stats = g534_stats._timing(cases)
    stats["pairs"] = g534_stats._quality(cases, issues)
    issues.update(f"{k}_excluded" for k, v in stats["timing"].items() if v["excluded"])
    return dict(
        status=f"{label}_REVIEW",
        arms=g534_stats.ARMS,
        review_reasons=sorted(issues),
        by_background={"4": stats},
        cases=cases,
    )


def check_checkpoint(plan):
    checkpoint = plan.get("g535_checkpoint", {})
    require(
        plan.get("g535_moe") is True
        and plan.get("g534_control") is True
        and all(checkpoint.get(k) == v for k, v in EXPECTED.items())
        and checkpoint.get("dtype") == "bfloat16"
        and checkpoint.get("expert_parallel") is False
        and checkpoint.get("tp") == 1
        and checkpoint.get("prefix_bytes") == 8192 * MOE.kv_bytes_per_token
        and checkpoint.get("kv_bytes_per_token") == MOE.kv_bytes_per_token
        and checkpoint.get("weight_bytes") == WEIGHT_BYTES
        and re.fullmatch(r"[a-f0-9]{64}", checkpoint.get("config_sha256", "")),
        "Missing or mismatched G5.35 model preflight",
    )
    return checkpoint


def verify(root, *, g536=False):
    plan = _read(root / "plan.json")
    require(not plan.get("g538_sweep"), "Use g538_verify.py on the G5.38 parent directory")
    require(not plan.get("g537_frequency"), "Use g537_verify.py on the G5.37 parent directory")
    require(plan.get("g536_graph", False) is g536, "Use g536_verify.py on the parent of both G5.36 deployments")
    checkpoint = check_checkpoint(plan)
    smoke = plan.get("g535_smoke", False)
    result = verify_repeats(
        root,
        "G535_SMOKE" if smoke else "G535",
        g534_verify._observe,
        orders=ORDERS,
        pairs=g534_stats.PAIRS,
        summarize=_smoke if smoke else g534_stats.summarize,
        case_details=g520_verify._details,
        expected_cases=1 if smoke else 24,
        expected_groups=1,
        plan_flag="g535_moe",
    )
    result.update(checkpoint=checkpoint, smoke=smoke)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    report = verify(parser.parse_args().root)
    print(json.dumps(report, separators=(",", ":"), allow_nan=False))
    raise SystemExit(1 if report["status"].endswith("_REVIEW") else 0)
