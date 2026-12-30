# SPDX-License-Identifier: Apache-2.0
"""Paired pure-decode curves and conservative, sampled load boundaries for G5.41."""

import csv
from math import ceil, isfinite
from statistics import median

from g1_verify import require
from g5_sweeps import CONTROL_SEED
from g541_plan import MODES, measured_loads
from g541_receipt import SAMPLES


def _sample(row):
    times = row["times_ns"]
    require(
        len(times) == SAMPLES
        and all(type(t) is int and t > 0 for t in times)
        and all(x < y for x, y in zip(times, times[1:])),
        "Invalid G5.41 full-batch clocks",
    )
    for key in ("client_tpot_ms", "client_p95_ms", "ttft_ms"):
        value = row[key]
        require(
            (value is None and key != "ttft_ms") or (type(value) in (int, float) and isfinite(value) and value >= 0),
            f"Invalid G5.41 {key}",
        )
    gaps = sorted(t - s for s, t in zip(times, times[1:]))
    return dict(
        span=times[-1] - times[0],
        worker_p95_ms=gaps[ceil(0.95 * len(gaps)) - 1] / 1e6,
        **{k: row[k] for k in ("client_tpot_ms", "client_p95_ms", "ttft_ms")},
    )


def _point(load, samples):
    # Summarize each seed first. In particular, a batch of 24 doesn't count as 24 independent observations.
    tpots = [s["span"] / (SAMPLES - 1) / 1e6 for s in samples]
    point = dict(load=load, seeds=len(samples))
    for name, values in (("worker_tpot_ms", tpots), ("tokens_s", [1000 * load / t for t in tpots])):
        point[name] = median(values)
        point[name + "_min"] = min(values)
        point[name + "_max"] = max(values)
    for key in ("worker_p95_ms", "client_tpot_ms", "client_p95_ms", "ttft_ms"):
        measured = [s[key] for s in samples if s[key] is not None]
        point[key] = median(measured) if measured else None
        if key.startswith("client_"):
            point[key + "_seeds"] = len(measured)
    return point


def _boundaries(curve, spans, smoke):
    """Require two non-overlapping intervals of diminishing returns on the same seeds."""
    result = dict(
        status="smoke" if smoke else "insufficient_grid",
        low_exit=None,
        high=None,
        confirmed_at=None,
        agreeing_seeds=[],
        unconfirmed=None,
    )
    loads = list(spans)
    seeds = spans[1]

    def slower(n, seed):
        return 5 * spans[n][seed] >= 6 * spans[1][seed]

    def weak(a, b, seed):
        # (Q_b / Q_a - 1) / (b / a - 1) <= 0.5, where Q is tokens/s.
        # Check integer durations to avoid rounding away a threshold tie.
        return 2 * b * spans[a][seed] <= (a + b) * spans[b][seed]

    for i, point in enumerate(curve):
        b = point["load"]
        # Require >=20% more streams on each leg, avoiding unstable slopes such as 23 -> 24.
        a = max((n for n in loads[:i] if 6 * n <= 5 * b), default=None)
        later = [n for n in loads[i + 1 :] if 5 * n >= 6 * b]
        rise = [s for s in seeds if slower(b, s)]
        point.update(
            tpot_vs_one_pct=median(100 * (spans[b][s] / spans[1][s] - 1) for s in seeds),
            tpot_rise_votes=len(rise),
            gain_from_load=a,
            relative_gain=None,
            weak_votes=None,
        )
        if not smoke and result["low_exit"] is None and len(rise) >= 5:
            result["low_exit"] = [loads[i - 1], b]
        if a is None:
            continue
        point["relative_gain"] = median((b * spans[a][s] / spans[b][s] - a) / (b - a) for s in seeds)
        votes = [s for s in rise if weak(a, b, s)]
        point["weak_votes"] = len(votes)
        if smoke or result["high"] is not None:
            continue
        if not later:
            if len(votes) >= 5 and result["unconfirmed"] is None:
                result.update(status="unconfirmed", unconfirmed=[a, b])
            continue
        result["status"] = "not_observed"
        # A later recovery in throughput or latency invalidates an early apparent knee.
        confirmed = [s for s in votes if all(slower(c, s) and weak(b, c, s) for c in later)]
        if len(confirmed) >= 5:
            result.update(status="observed", high=[a, b], confirmed_at=later[0], agreeing_seeds=sorted(confirmed))
    return result


def summarize(rows, *, loads, smoke):
    loads = measured_loads(list(loads), smoke)
    samples = {n: {} for n in loads}
    expected = set(range(CONTROL_SEED + 1, CONTROL_SEED + (2 if smoke else 7)))
    for row in rows:
        n, seed = row["load"], row["seed"]
        require(
            type(n) is int and n in samples and type(seed) is int and type(row["warmup"]) is bool,
            "Invalid G5.41 trial",
        )
        if row["warmup"]:
            continue
        require(seed in expected and seed not in samples[n], "Invalid or duplicate G5.41 timing seed")
        samples[n][seed] = _sample(row)
    require(all(set(group) == expected for group in samples.values()), "Incomplete G5.41 paired seeds")
    curve = [_point(n, list(group.values())) for n, group in samples.items()]
    spans = {n: {s: v["span"] for s, v in group.items()} for n, group in samples.items()}
    return dict(curve=curve, knee=_boundaries(curve, spans, smoke))


def _range(pair):
    return f"({pair[0]}, {pair[1]}]" if pair else "not observed"


def _caption(knee):
    if knee["status"] == "smoke":
        return "Smoke test only. No load boundaries estimated."
    high = knee["status"].replace("_", " ")
    if knee["high"]:
        high = f"{_range(knee['high'])} confirmed at {knee['confirmed_at']} streams"
    elif knee["unconfirmed"]:
        high = f"{_range(knee['unconfirmed'])} unconfirmed"
    return f"Low-load exit {_range(knee['low_exit'])}    /    High-load onset {high}"


def table(stats):
    lines = [
        _caption(stats["knee"]),
        "",
        "| Load | Seeds | Worker ms/token | Worker p95 ms | Tokens/s | Client ms/token | Client p95 ms | TPOT vs 1 |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for p in stats["curve"]:
        clients = []
        for k in ("client_tpot_ms", "client_p95_ms"):
            clients.append("-" if p[k] is None else f"{p[k]:.3f} ({p[k + '_seeds']}/{p['seeds']})")
        lines.append(
            f"| {p['load']} | {p['seeds']} | {p['worker_tpot_ms']:.3f} | {p['worker_p95_ms']:.3f} |"
            f" {p['tokens_s']:.1f} | {clients[0]} | {clients[1]} | {p['tpot_vs_one_pct']:+.1f}% |"
        )
    return "\n".join(lines)


def _svg(stats, mode):
    """Draw independent zero-based axes with true numeric concurrency spacing."""
    curve, knee = stats["curve"], stats["knee"]
    result = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1120 490" width="1120" height="490">',
        '<rect width="1120" height="490" fill="white"/>',
        '<g font-family="Arial, sans-serif" fill="#172943" font-size="13">',
        f'<text x="42" y="43" font-size="24" font-weight="bold">G5.41   /   Pure decode   /   {mode.upper()}</text>',
        f'<text x="42" y="75" font-size="16">{_caption(knee)}</text>',
    ]
    # Distinct panels keep both bands visible even when both boundaries fall in the same interval.
    for left, key, title, color, boundary, fill in (
        (82, "worker_tpot_ms", "Worker TPOT (ms/token)", "#1561a5", "low_exit", "#dcebf9"),
        (632, "tokens_s", "Decode throughput (tokens/s)", "#087568", "high", "#fce5c1"),
    ):
        limit = max(p[key + "_max"] for p in curve) * 1.12

        def xpos(n, left=left):
            return left + n * 435 / curve[-1]["load"]

        def ypos(v, limit=limit):
            return 378 - v * 238 / limit

        result.append(f'<text x="{left}" y="116" font-size="17" font-weight="bold">{title}</text>')
        if knee[boundary]:
            legend = "Low-load exit" if boundary == "low_exit" else "Confirmed high-load onset"
            x = 621 if boundary == "low_exit" else 815
            result.append(f'<rect x="{x}" y="455" width="15" height="12" fill="{fill}"/>')
            result.append(f'<text x="{x + 23}" y="466">{legend}</text>')
            a, b = knee[boundary]
            result.append(f'<rect x="{xpos(a)}" y="140" width="{xpos(b) - xpos(a)}" height="238" fill="{fill}"/>')
        for i in range(5):
            value = limit * i / 4
            y = ypos(value)
            result.extend(
                [
                    f'<path d="M{left} {y}h435" stroke="#d4dfe9"/>',
                    f'<text x="{left - 9}" y="{y + 4}" text-anchor="end">{value:.1f}</text>',
                ]
            )
        points = " ".join(f"{xpos(p['load'])},{ypos(p[key])}" for p in curve)
        result.append(f'<polyline fill="none" stroke="{color}" stroke-width="2.7" points="{points}"/>')
        for p in curve:
            x, y = xpos(p["load"]), ypos(p[key])
            high, low = ypos(p[key + "_max"]), ypos(p[key + "_min"])
            result.extend(
                [
                    f'<path d="M{x} {low}V{high}" stroke="{color}" stroke-width="2" opacity="0.55"/>',
                    f'<circle cx="{x}" cy="{y}" r="4" fill="{color}" stroke="white"/>',
                    f'<text x="{x}" y="401" text-anchor="middle">{p["load"]}</text>',
                ]
            )
        result.append(f'<text x="{left + 217}" y="426" text-anchor="middle">Concurrent decode streams</text>')
    result.extend(
        [
            '<text x="42" y="466">Points show seed medians. Bars show the seed range.</text>',
            "</g></svg>",
        ]
    )
    return "\n".join(result)


def write_outputs(folder, stats, mode):
    require(mode in MODES, "Unknown G5.41 execution mode")
    path = folder / f"{mode}-curve.csv"
    chart = folder / f"{mode}-curve.svg"
    with path.open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=list(stats["curve"][0]))
        writer.writeheader()
        writer.writerows(stats["curve"])
    chart.write_text(_svg(stats, mode), encoding="utf-8")
    return path, chart
