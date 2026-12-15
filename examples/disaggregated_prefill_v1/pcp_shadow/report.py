# SPDX-License-Identifier: Apache-2.0
"""Rebuild the PCP experiment summary from one run's client traces and Decoder logs."""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median


def p95(values: list[float]) -> float | None:
    """Nearest rank, including samples at the upper boundary for small groups."""
    return sorted(values)[math.ceil(0.95 * len(values)) - 1] if values else None


def stats(rows: list[dict]) -> dict:
    ok = [r for r in rows if r["ok"]]
    tpot = [r["tpot_ms"] for r in ok if r["tpot_ms"] is not None]
    routes = Counter(r["final_route"] for r in ok)
    max_gap = 0
    windows = {}
    for r in ok:
        if r.get("send_ns") is not None and r.get("done_ns") is not None:
            start, stop = windows.get(r["round"], (r["send_ns"], r["done_ns"]))
            windows[r["round"]] = (min(start, r["send_ns"]), max(stop, r["done_ns"]))
        times = [t for t, count in r["chunks"] if count]
        for start, end in zip(times, times[1:]):
            max_gap = max(max_gap, end - start)
    seconds = sum(stop - start for start, stop in windows.values()) / 1e9
    return {
        "n": len(rows),
        "failed": len(rows) - len(ok),
        "n_tpot": len(tpot),
        "tpot_p50_ms": median(tpot) if tpot else None,
        "tpot_p95_ms": p95(tpot),
        "ttft_p95_ms": p95([r["ttft_ms"] for r in ok if r["ttft_ms"] is not None]),
        "max_chunk_gap_ms": max_gap / 1e6 if max_gap else None,
        "output_tokens_per_s": sum(r["n_tokens"] for r in ok) / seconds if seconds and len(ok) == len(rows) else None,
        "routes": dict(routes),
        "fallbacks": sum(bool(r["admission_fallback"]) for r in ok),
        "local_rate": routes["decoder_local"] / len(ok) if ok else None,
    }


def read_shadow(path: Path, rows: list[dict]) -> list[dict]:
    """Match the client ID inside the decorated vLLM request ID, within this service lifetime."""
    if not rows or not path.is_file():
        return []
    # Include warmup IDs while matching so a short ID cannot steal a warmup record.
    requests = {key: r for r in rows if r["role"] == "append" for key in (r["request_id"], r.get("response_id")) if key}
    ids = sorted(requests, key=len, reverse=True)
    matched = {}
    with path.open(errors="replace") as log:
        # Worker output and access logs can be concatenated before a newline.
        for payload in (part for line in log for part in line.split("append_pcp_shadow ")[1:]):
            fields = dict(part.split("=", 1) for part in payload.split() if "=" in part)
            key = next((i for i in ids if i in fields.get("request", "")), None)
            if key is None:
                continue
            row = requests[key]
            rid = row["request_id"]
            if rid in matched or not row["round"] or not row["ok"] or row["final_route"] != "decoder_local":
                continue
            try:
                # The last number can run into the next log prefix. Recover it
                # only when the text agrees with the logged token budget.
                helper = str(int(fields["scheduled"]) - int(fields["would_owner"]))
                tail = fields["would_helper"].split("\x1b")[0]
                if tail != helper and (tail.isdecimal() or not tail.startswith(helper)):
                    continue
                fields["would_helper"] = helper
                matched[rid] = {
                    "round": row["round"],
                    "request_id": rid,
                    "reason": fields["reason"],
                    **{
                        key: int(fields[key].split("\x1b")[0])
                        for key in (
                            "step",
                            "local_hit",
                            "start",
                            "prompt",
                            "scheduled",
                            "block",
                            "generating_peers",
                            "would_owner",
                            "would_helper",
                        )
                    },
                }
            except (ValueError, KeyError):
                # An interrupted log line cannot establish a match.
                continue
    return list(matched.values())


def compare(arms: dict, rows: dict, config: dict) -> dict | None:
    if config.get("mode") not in ("ab", "all") and not ("A" in rows and "B" in rows):
        return None
    pairs = defaultdict(lambda: {"A": [], "B": []})
    for arm in ("A", "B"):
        for row in rows.get(arm, []):
            pairs[row["round"]][arm].append(row)
    total = config.get("rounds", 0) * config.get("pairs", 1)
    results = []
    # Include interrupted rounds even if neither arm wrote any requests.
    for number in sorted(set(pairs) | set(range(1, total + 1))):
        pair = pairs[number]
        errors = []
        if total and number > total:
            errors.append("unexpected round")
        indexed = {arm: {(r["role"], r["index"]): r for r in group} for arm, group in pair.items()}
        a, b = indexed["A"], indexed["B"]
        if any(len(indexed[arm]) != len(group) for arm, group in pair.items()):
            errors.append("duplicate request")
        if "sessions" in config:
            expected = Counter(warm=config["sessions"], append=config["sessions"], bg=config["background"])
            if any(Counter(r["role"] for r in group) != expected for group in pair.values()):
                errors.append("unexpected request counts")
        if not a or a.keys() != b.keys():
            errors.append("unpaired requests")
        if any(not r["ok"] for group in pair.values() for r in group):
            errors.append("request failure")
        for arm, group in pair.items():
            launches = [r["send_ns"] for r in group if r["role"] == "append" and r.get("send_ns") is not None]
            ends = [r["last_ns"] for r in group if r["role"] == "bg" and r.get("last_ns") is not None]
            if launches and ends and max(launches) >= min(ends):
                errors.append(f"{arm} background ended before injection")
        seeds = {r["seed"] for group in pair.values() for r in group}
        if len(seeds) != 1:
            errors.append("seed mismatch")
        common = a.keys() & b.keys()
        if any(a[k]["prompt_sha256"] != b[k]["prompt_sha256"] for k in common):
            errors.append("prompt mismatch")
        if any(a[k]["n_tokens"] != b[k]["n_tokens"] for k in common):
            errors.append("output length mismatch")
        bg = {arm: stats([r for r in group if r["role"] == "bg"]) for arm, group in pair.items()}
        if any(not s["n_tpot"] or s["n_tpot"] != s["n"] for s in bg.values()):
            errors.append("missing background TPOT")
        left, right = bg["A"]["tpot_p95_ms"], bg["B"]["tpot_p95_ms"]
        results.append(
            {
                "round": number,
                "seeds": sorted(seeds),
                "errors": errors,
                "output_hash_mismatches": sum(a[k]["output_sha256"] != b[k]["output_sha256"] for k in common),
                "A_bg_tpot_p95_ms": left,
                "B_bg_tpot_p95_ms": right,
                "bg_tpot_p95_delta_ms": None if errors else right - left,
            }
        )
    valid = bool(results) and not any(pair["errors"] for pair in results)
    if valid and not arms["B"]["append"]["local_rate"]:
        for pair in results:
            pair["errors"].append("no B follow-up finished locally")
            pair["bg_tpot_p95_delta_ms"] = None
        valid = False
    delta = arms["B"]["bg"]["tpot_p95_ms"] - arms["A"]["bg"]["tpot_p95_ms"] if valid else None
    overall = arms["B"]["all"]["tpot_p95_ms"] - arms["A"]["all"]["tpot_p95_ms"] if valid else None
    return {"valid": valid, "bg_tpot_p95_delta_ms": delta, "all_tpot_p95_delta_ms": overall, "pairs": results}


def display(report: dict) -> None:
    def fmt(v):
        return f"{v:.3f}" if v is not None else "-"

    print("Arm  Group    N  Failed  TPOT-p50  TPOT-p95  TTFT-p95   Max-gap   Local   Fallbacks   [ms]")
    for arm, groups in report["arms"].items():
        for group, s in groups.items():
            local = f"{s['local_rate']:.1%}" if s["local_rate"] is not None else "-"
            print(
                f"{arm:3} {group:6} {s['n']:4} {s['failed']:7} {fmt(s['tpot_p50_ms']):>9} {fmt(s['tpot_p95_ms']):>9}"
                f" {fmt(s['ttft_p95_ms']):>9} {fmt(s['max_chunk_gap_ms']):>9} {local:>7} {s['fallbacks']:11}"
            )
    if "S" in report["arms"]:
        s = report["shadow"]
        print(
            f"Shadow matched={s['matched']} unmatched={s['unmatched']} candidates={s['candidates']} "
            f"with_peers={s['with_peers']} reasons={s['reasons']}"
        )
    if c := report["comparison"]:
        if c["valid"]:
            print(f"Background TPOT p95 (B - A) = {c['bg_tpot_p95_delta_ms']:+.3f} ms")
            print(f"All requests TPOT p95 (B - A) = {c['all_tpot_p95_delta_ms']:+.3f} ms")
        else:
            print("Invalid A/B comparison. Check comparison.pairs in summary.json.")


def summarize(root: Path, *, preview=False) -> dict:
    config_path = root / "config.json"
    config = json.loads(config_path.read_text()) if config_path.exists() else {}
    rows = defaultdict(list)
    observations = []
    direct = root / "requests.jsonl"
    paths = [direct] if direct.is_file() else sorted(root.glob("*/requests.jsonl"))
    for path in paths:
        with path.open() as stream:
            records = [json.loads(line) for line in stream if line.strip()]
        for r in records:
            if r["round"] > 0:
                rows[r["arm"]].append(r)
        observations.extend(read_shadow(path.with_name("decoder.log"), [r for r in records if r["arm"] == "S"]))
    arms = {
        arm: {
            "all": stats(group),
            **{role: stats([r for r in group if r["role"] == role]) for role in ("bg", "append", "warm")},
        }
        for arm, group in sorted(rows.items())
    }
    local = sum(r["ok"] and r["role"] == "append" and r["final_route"] == "decoder_local" for r in rows.get("S", []))
    candidates = [item for item in observations if item["reason"] == "candidate"]
    shadow = {
        "matched": len(observations),
        "unmatched": local - len(observations),
        "candidates": len(candidates),
        "with_peers": sum(item["generating_peers"] > 0 for item in candidates),
        "reasons": dict(Counter(item["reason"] for item in observations)),
        "observations": observations,
    }
    if preview:
        return {"arms": arms, "shadow": shadow}
    report = {"arms": arms, "shadow": shadow, "comparison": compare(arms, rows, config)}
    (root / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    display(report)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="Experiment directory containing one subdirectory per service run")
    args = parser.parse_args()
    if not (args.root / "requests.jsonl").is_file() and not any(args.root.glob("*/requests.jsonl")):
        parser.error("No requests.jsonl found. Select one experiment directory, e.g. main.")
    summarize(args.root)
