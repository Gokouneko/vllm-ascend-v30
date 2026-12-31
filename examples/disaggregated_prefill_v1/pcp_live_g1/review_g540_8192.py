# SPDX-License-Identifier: Apache-2.0
"""Compare 8192-token appends with four or eight owner streams and two streams per helper."""

import argparse
import lzma
from pathlib import Path

import g540_stats as stats
from g1_verify import require
from g5_sweeps import CONTROL_SEED
from review_g540_order import _inputs, _read, _select


def _row(report, owner):
    cell = report["by_background"][str(owner)]["by_helper_load"]["2"]["by_length"]["8192"]
    net = cell["net_saved_stream_ms_per_token"]
    require(net["n"] == 6, "Expected all six timing seeds")
    for turn in ("append", "reuse"):
        score = cell["paired_scores"][turn]
        require(score["n"] == score["both_correct"] == 12 and not score["excluded"], f"Incomplete or wrong {turn}")
    own = cell["timing"][stats.TPOT]
    helpers = cell["helpers"]["tpot_ms"]
    local, pcp = (
        (owner * own["mean_ms"][side] + 6 * helpers["mean_ms"][side]) / (owner + 6) for side in ("native", "pcp")
    )
    return (
        f"{owner:>5}           2  {stats._pair(own):>15}  {stats._pair(helpers):>15}  {local:>7.3f}/{pcp:<7.3f}"
        f"  {100 * (local - pcp) / local:+7.3f}%  {net['mean']:+8.3f}  {net['positive_seeds']}/6"
    )


def compare(four, eight):
    """Require the same six inputs, without pooling observations across deployments."""
    for report in (four, eight):
        stats.review(report)
    for report, owner, loads in ((four, 4, [1, 2]), (eight, 8, [2, 3, 4])):
        require(
            report["owner_loads"] == [owner]
            and report["helper_loads"] == loads
            and report["lengths"] == [8192]
            and not report["smoke"]
            and report.get("answer_reuse") is True,
            f"Expected a formal 8192-token answer-reuse run with owner {owner} and helpers {loads}",
        )
    for key in ("devices", "checkpoint", "budget", "max_model_len", "gpu_memory_utilization"):
        require(four[key] == eight[key], f"Deployment differs in {key}")
    # Each owner's graph shapes and KV capacity were checked separately by stats.review.
    for key in ("helper_blocks", "block_bytes", "hccl_mb", "audit_reference"):
        require(four["memory"][key] == eight["memory"][key], f"Memory settings differ in {key}")
    left, right = _select(four, 4, 2, 8192), _select(eight, 8, 2, 8192)
    require(left.keys() == right.keys() == set(range(CONTROL_SEED + 1, CONTROL_SEED + 7)), "Timing seeds differ")
    for seed, a in left.items():
        b = right[seed]
        require(a["order"] == b["order"], f"Trial order differs for {seed}")
        require(
            a["history_and_background_sha256"] == b.get("history_and_first4_background_sha256"),
            f"History or first four background inputs differ for {seed}",
        )
        # The full history digest on the eight-stream run also covers the four extra prompts.
        ref = _inputs(a, "native1")[1:]
        require(
            all(_inputs(c, slot)[1:] == ref for c in (a, b) for slot in stats.SLOTS),
            f"Append, follow-up or helper inputs differ for {seed}",
        )
    return "\n".join(
        (
            "Descriptive comparison across deployments. Each row uses its own B1 baseline.",
            "8192-token appends. TPOT in ms/token (B1/PCP4). Net savings in stream-ms/token.",
            "owner  per-helper       owner TPOT      helper TPOT         all TPOT      gain       net  winning seeds",
            _row(four, 4),
            _row(eight, 8),
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("owner4", type=Path, help="4-stream summary.json or complete .xz")
    parser.add_argument("owner8", type=Path, help="8-stream summary.json or complete .xz")
    args = parser.parse_args()
    try:
        print(compare(_read(args.owner4), _read(args.owner8)))
    except (KeyError, ValueError, OSError, lzma.LZMAError) as exc:
        parser.error(f"Cannot compare these runs: {exc}")
