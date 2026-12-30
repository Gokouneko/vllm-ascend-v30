# SPDX-License-Identifier: Apache-2.0
"""Export matched G5.39 trials with separate peak, cumulative and exchange timings."""

import argparse
import csv
import json
from pathlib import Path

import g539_stats
from g1_verify import require


def paired_rows(report):
    g539_stats.review(report)
    baseline = {}
    for c in report["cases"]:
        if c["chunks"] == 1:
            baseline[c["mode"], c["background"], c["owner"], c["seed"]] = c["arms"]
    for c in report["cases"]:
        load, seed = c["background"], c["seed"]
        if seed not in report["by_background"][str(load)]["matched_seeds"]:
            continue
        for repeat in (1, 2):
            slot = f"pcp{repeat}"
            single = baseline[c["mode"], load, c["owner"], seed][slot]
            native, pcp = c["arms"][f"native{repeat}"], c["arms"][slot]
            ref, x, y = (a["timing"] for a in (single, native, pcp))
            steps = pcp["steps"]
            require(all(0 <= t["exchange_ms"] <= t["mixed_ms"] for t in steps), "Exchange outside mixed step")
            yield dict(
                mode=c["mode"],
                background=load,
                owner=c["owner"],
                seed=seed,
                repeat=repeat,
                chunks=c["chunks"],
                native_tpot_ms=x[g539_stats.TPOT],
                pcp_tpot_ms=y[g539_stats.TPOT],
                single_pcp_tpot_ms=ref[g539_stats.TPOT],
                delta_vs_single_pcp_ms=y[g539_stats.TPOT] - ref[g539_stats.TPOT],
                pcp_peak_ms=y[g539_stats.PEAK],
                single_pcp_peak_ms=ref[g539_stats.PEAK],
                pcp_ttft_ms=y[g539_stats.TTFT],
                single_pcp_ttft_ms=ref[g539_stats.TTFT],
                mixed_ms=y["mixed_ms"],
                exchange_ms=y["exchange_ms"],
                mixed_minus_exchange_ms=y["mixed_ms"] - y["exchange_ms"],
                ttft_minus_mixed_ms=y[g539_stats.TTFT] - y["mixed_ms"],
                mixed_gap_excess_ms=y["mixed_gap_excess_ms"],
                append_matches_native=native["outputs_sha256"]["append"] == pcp["outputs_sha256"]["append"],
                append_matches_single_pcp=single["outputs_sha256"]["append"] == pcp["outputs_sha256"]["append"],
                reuse_eligible=c["comparisons"][f"native{repeat}_vs_{slot}"]["eligible"]["reuse"],
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("summary", type=Path)
    parser.add_argument("--csv", type=Path, required=True, help="New file for matched timing pairs")
    args = parser.parse_args()
    rows = list(paired_rows(json.loads(args.summary.read_bytes())))
    require(rows, "No matched paired timings")
    with args.csv.open("x", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"{len(rows)} pairs written to {args.csv}")
