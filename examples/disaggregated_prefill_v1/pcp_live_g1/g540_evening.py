# SPDX-License-Identifier: Apache-2.0
"""Offline comparison of two reviewed G5.40 validation runs with opposite trial orders."""

import csv
from itertools import product
from pathlib import Path
from statistics import mean

from g1_verify import require
from g534_stats import REPEATS, TPOT
from g540_plan import VALIDATION_BASE, VALIDATION_LENGTHS, VALIDATION_LOADS
from g540_stats import TTFT, _cost
from review_g540_order import compare_reviewed

METRICS = {
    "owner_tpot": ("timing", TPOT),
    "helper_tpot": ("helpers", "tpot_ms"),
    "helper_max_gap": ("helpers", "max_gap_ms"),
    "append_ttft": ("timing", TTFT),
    "prep_ttft": ("timing", "warm_plus_ttft_ms"),
}
FIELDS = (
    "owner",
    "per_helper",
    "tokens",
    "streams",
    "fixed_pcp",
    "status",
    "reason",
    "first_gain_pct",
    "second_gain_pct",
    "abba_gain_pct",
    "baab_gain_pct",
    "first_candidate",
    "second_candidate",
    "helper_outputs_changed",
    "all_b1_ms",
    "all_pcp4_ms",
    "gain_pct",
    "positive_seeds",
    "n_seeds",
    *(f"{metric}_{side}_ms" for metric in METRICS for side in ("b1", "pcp4")),
    *(f"{turn}_{score}" for turn in ("append", "reuse") for score in ("n", "both_correct", "changed", "excluded")),
)


def _fixed(owner, helper, tokens):
    return helper == 2 or (helper == 4 and (tokens == 4096 or owner == 32))


def _order_gain(reports, owner, helper, tokens, order):
    # Each deployment has three ABBA and three BAAB cases per cell.
    cases = [
        c
        for report in reports
        for c in report["cases"]
        if (c["background"], c["helper_load"], c["suffix"], c["order"]) == (owner, helper, tokens, order)
    ]
    require(len({c["seed"] for c in cases}) == len(cases) == 6, f"Incomplete {order}")
    local, pcp = (
        mean(_cost(c["arms"][f"{arm}{i}"], owner)["timing"]["all_streams"] for c in cases for i in REPEATS)
        for arm in ("native", "pcp")
    )
    return 100 * (local - pcp) / local


def _pair(first, second, owner, helper, tokens):
    for report, reverse in ((first, False), (second, True)):
        require(
            report["seed_base"] == VALIDATION_BASE and report.get("g540_reverse_arms", False) is reverse,
            "Expected validation followed by its reverse",
        )
    pair = compare_reviewed(first, second, owner, helper, tokens)
    cells = [
        report["by_background"][str(owner)]["by_helper_load"][str(helper)]["by_length"][str(tokens)]
        for report in (first, second)
    ]
    data = dict(
        all_b1_ms=pair["local_ms"],
        all_pcp4_ms=pair["pcp_ms"],
        gain_pct=pair["gain_pct"],
        positive_seeds=pair["positive_seeds"],
        n_seeds=len(pair["by_seed"]),
        helper_outputs_changed=sum(cell["helpers"]["changed"] for cell in cells),
    )
    for order in ("ABBA", "BAAB"):
        data[f"{order.lower()}_gain_pct"] = _order_gain((first, second), owner, helper, tokens, order)
    # With six matched seeds and two repeats per order, each round contributes exactly half.
    for name, cell in zip(("first", "second"), cells):
        local, pcp = (
            owner * cell["timing"][TPOT]["mean_ms"][side] + 3 * helper * cell["helpers"]["tpot_ms"]["mean_ms"][side]
            for side in ("native", "pcp")
        )
        data[f"{name}_gain_pct"] = 100 * (local - pcp) / local
        data[f"{name}_candidate"] = int(cell["timing_candidate"])
    for metric, (section, key) in METRICS.items():
        values = [cell[section][key] for cell in cells]
        # A coalesced streaming response can hide the peak while preserving end-to-end TPOT.
        if metric == "helper_max_gap" and any(v["n"] != 6 for v in values):
            continue
        require(all(v["n"] == 6 for v in values), f"Incomplete {metric}")
        for arm, side in (("native", "b1"), ("pcp", "pcp4")):
            data[f"{metric}_{side}_ms"] = mean(v["mean_ms"][arm] for v in values)
    failed = []
    for turn in ("append", "reuse"):
        for key in ("n", "both_correct", "changed", "excluded"):
            data[f"{turn}_{key}"] = sum(c["paired_scores"][turn][key] for c in cells)
        if data[f"{turn}_n"] != 24 or data[f"{turn}_both_correct"] != 24 or data[f"{turn}_excluded"]:
            failed.append(turn)
    data.update(status="quality_failed" if failed else "paired", reason=" ".join(failed))
    return data


def _policy(rows):
    lines = [
        f"Offline estimate for owner {rows[0]['owner']} only. No runtime policy changes.",
        "Each cell occurs once. Background TPOT is weighted by owner + 3 x per-helper streams.",
        "The fixed rule enables PCP4 at 2 streams per helper and at 4 for 4096 tokens or owner 32.",
        "It always uses B1 at 5 streams per helper.",
    ]
    if any(row["status"] != "paired" for row in rows):
        lines.append("Unavailable due to incomplete or invalid pairs. See the paired CSV.")
    else:
        streams = sum(row["streams"] for row in rows)
        baseline = sum(row["streams"] * row["all_b1_ms"] for row in rows) / streams
        lines.append(f"Streams={streams}. Positive gain means faster than all off.")
        for name in ("all_off", "all_on", "fixed"):
            total = 0
            for row in rows:
                enabled = name == "all_on" or (name == "fixed" and row["fixed_pcp"])
                total += row["streams"] * row["all_pcp4_ms" if enabled else "all_b1_ms"]
            tpot = total / streams
            lines.append(f"{name} TPOT={tpot:.4f} ms/token gain={100 * (baseline - tpot) / baseline:+.3f}%")
    return "\n".join(lines) + "\n"


def export_pair(first: dict, second: dict, out: Path):
    """Export six rows, keeping failed comparisons visible and out of policy estimates."""
    (owner,) = first["owner_loads"]
    require(owner in (24, 32), "Expected owner load 24 or 32")
    rows = []
    for helper, tokens in product(VALIDATION_LOADS, VALIDATION_LENGTHS):
        row = dict(
            owner=owner,
            per_helper=helper,
            tokens=tokens,
            streams=owner + 3 * helper,
            fixed_pcp=int(_fixed(owner, helper, tokens)),
        )
        try:
            row.update(_pair(first, second, owner, helper, tokens))
        except (KeyError, ValueError) as exc:
            row.update(status="unmatched", reason=str(exc))
        rows.append(row)
    with (out / f"paired{owner}.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: f"{v:.6f}" if isinstance(v, float) else v for k, v in row.items()})
    (out / f"policy{owner}.txt").write_text(_policy(rows), encoding="utf-8")
