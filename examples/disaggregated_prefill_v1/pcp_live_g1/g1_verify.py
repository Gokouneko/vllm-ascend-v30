# SPDX-License-Identifier: Apache-2.0
"""Independently audit the recorded B1/B2/C runs. No device or vLLM import."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

LAYERS = 28
KV_SHAPE = (2, 4096, 8, 128)
TURNS = ("prime", "append", "reuse")


def digest(ids):
    return hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def validate_arm(folder, config):
    mode = folder.name
    rows = [json.loads(line) for line in (folder / "requests.jsonl").read_text().splitlines() if line.strip()]
    shadow = json.loads((folder / "shadow.json").read_text())
    w = json.loads((folder / "worker.json").read_text())
    require(len(rows) == 3 and len(shadow) == 2, "expected three turns and two shadow observations")
    for key in ("request_id", "response_id"):
        require(all(r[key] for r in rows) and len({r[key] for r in rows}) == 3, f"missing or repeated {key}")
    history = []
    for i, row in enumerate(rows):
        turn = TURNS[i]
        size = (8161, 12288, 12416)[i]
        prompt, outputs = row["prompt_ids"], row["output_ids"]
        require(
            (row["mode"], row["turn"], row["round"], row["role"]) == (mode, turn, i + 1, "append" if i else "warm"),
            f"{turn} identity",
        )
        require(
            row["session"] and row["session"] == rows[0]["session"] and row["seed"] == config["seed"],
            f"{turn} session or seed mismatch",
        )
        route = "decoder_local" if i else "pd"
        require(
            row["ok"] is True
            and row["initial_route"] == row["final_route"] == route
            and row["admission_fallback"] is False,
            f"{turn} routing or admission failure",
        )
        require(
            len(prompt) == row["prompt_tokens"] == size and len(outputs) == row["n_tokens"] == 32, f"{turn} token count"
        )
        require(
            prompt[: len(history)] == history
            and all(type(t) is int and 0 <= t < w["vocab_size"] for t in prompt + outputs),
            f"{turn} invalid history or token IDs",
        )
        require(
            digest(prompt) == row["prompt_sha256"] and digest(outputs) == row["output_sha256"],
            f"{turn} digest mismatch",
        )
        history = prompt + outputs
        if i:
            obs = next(record for record in shadow if record["request_id"] == row["request_id"])
            hit = 8192 if i == 1 else 12288
            expected = dict(
                round=i + 1, local_hit=hit, start=hit, scheduled=size - hit, prompt=size, generating_peers=0, block=128
            )
            if i == 1:
                expected.update(reason="candidate", would_owner=2048, would_helper=2048)
            require(all(obs[k] == v for k, v in expected.items()), f"{turn} scheduler mismatch")
    append = rows[1]
    require(w["mode"] == mode and w["scheduled"] == 4096 and w["committed"] is True, "D step not committed")
    require(
        any(append[k] in w["request"] for k in ("request_id", "response_id"))
        and w["prompt_sha256"] == append["prompt_sha256"],
        "D request or prompt mismatch",
    )
    require(
        w["visible"] == str(config["d_device"]) and w["pid"] > 0 and w["model"] == config["model"],
        "wrong decoder or model",
    )
    require(len(w["prefix_sha256"]) == 64 and len(bytes.fromhex(w["prefix_sha256"])) == 32, "prefix hash")
    require(w["suffix_ids_sha256"] == digest(append["prompt_ids"][-2048:]), "H input mismatch")
    split = mode == "C"
    require(
        w["counts"] == [2048 if split else 4096] * LAYERS and all(type(n) is int for n in w["counts"]),
        "wrong per-layer D query counts",
    )
    tx = 28 * 2 * 10240 * 8 * 128 * 2 + 2048 * 8 if split else 0
    rx = 28 * 2 * 2048 * 8 * 128 * 2 + 2048 * 2 if split else 0
    require((w["tx_bytes"], w["rx_bytes"]) == (tx, rx), "D traffic mismatch")
    peer = folder / "helper.json"
    require(peer.exists() == split, "unexpected or missing H")
    h = None
    if split:
        h = json.loads(peer.read_text())
        require(
            h["helper_model"] is True and h["model"] == w["model"] and w["calls"] == h["calls"] == 58,
            "H model or calls",
        )
        require(
            h["visible"] == str(config["helper_device"]) != w["visible"] and h["pid"] > 0 and h["pid"] != w["pid"],
            "H device or process",
        )
        require(
            h["request"] == w["request"]
            and h["prompt_sha256"] == w["prompt_sha256"]
            and h["token_sha256"] == w["suffix_ids_sha256"],
            "H request or token mismatch",
        )
        require(
            h["counts"] == [2048] * LAYERS
            and all(type(n) is int for n in h["counts"])
            and (h["tx_bytes"], h["rx_bytes"]) == (rx, tx),
            "H per-layer query counts or traffic mismatch",
        )
    # Keep the compact report self-contained for transfer from an offline machine.
    keys = ("turn", "request_id", "response_id", "prompt_sha256", "output_sha256", "final_route")
    summary = dict(worker=w, helper=h, shadow=shadow, turns=[{k: r[k] for k in keys} for r in rows])
    return rows, summary


def compare_tensor(path_a, path_b, shape, *, bf16):
    """Compare raw bits, converting bounded chunks to FP64 for reductions."""
    import numpy as np

    dtype = "<u2" if bf16 else "<f4"
    count = int(np.prod(shape))
    require(count > 0, "empty tensor")
    for path in (path_a, path_b):
        require(path.stat().st_size == count * np.dtype(dtype).itemsize, f"invalid size of {path}")
    a, b = (np.memmap(p, dtype=dtype, mode="r") for p in (path_a, path_b))
    first = None
    peak = err = norm = 0.0
    for offset in range(0, count, 1 << 19):
        x, y = (t[offset : offset + (1 << 19)] for t in (a, b))
        if bf16:
            x, y = ((t.astype("<u4") << 16).view("<f4") for t in (x, y))
        if first is None:
            different = x.view("<u4") != y.view("<u4")
            if different.any():
                k = int(different.argmax())
                first = [int(i) for i in np.unravel_index(offset + k, shape)]
        if not bf16:
            # Some models mask unused vocabulary rows with -inf.
            masked = np.isneginf(x) & np.isneginf(y)
            x, y = x[~masked], y[~masked]
            if not x.size:
                continue
        require(np.isfinite(x).all() and np.isfinite(y).all(), f"nonfinite values in {path_a} or {path_b}")
        ref = x.astype(np.float64)
        delta = y - ref
        peak = max(peak, float(np.max(np.abs(delta))))
        err += float(np.sum(delta * delta))
        norm += float(np.sum(ref * ref))
    result = dict(
        first_difference=first, max_abs=peak, relative_l2=(err / norm) ** 0.5 if norm else (None if err else 0.0)
    )
    if not bf16:
        require(np.isfinite(a).any() and np.isfinite(b).any(), "all logits masked")
        result.update(top1=[int(a.argmax()), int(b.argmax())])
    return result


def compare_pair(root, other, validated):
    rows_a, a = validated["B1"]
    rows_b, b = validated[other]
    a, b = a["worker"], b["worker"]
    require(a["vocab_size"] == b["vocab_size"], "vocabulary size mismatch")
    prompts = [t for t, r, s in zip(TURNS, rows_a, rows_b) if r["prompt_ids"] != s["prompt_ids"]]
    token = next(
        (
            dict(turn=t, index=i, baseline=x, actual=y)
            for t, r, s in zip(TURNS, rows_a, rows_b)
            for i, (x, y) in enumerate(zip(r["output_ids"], s["output_ids"]))
            if x != y
        ),
        None,
    )
    left, right = root / "B1", root / other
    logits = compare_tensor(left / "logits.bin", right / "logits.bin", (a["vocab_size"],), bf16=False)
    top1_ok = logits["top1"] == [r[1]["output_ids"][0] for r in (rows_a, rows_b)]
    layers = []
    for layer in range(LAYERS):
        name = f"layer-{layer:02d}.bin"
        layers.append(compare_tensor(left / name, right / name, KV_SHAPE, bf16=True))
    first_layer = next((i for i, metrics in enumerate(layers) if metrics["first_difference"] is not None), None)
    same_prefix = a["prefix_sha256"] == b["prefix_sha256"]
    if prompts or token or not top1_ok:
        status = "G1_FAIL"
    elif not same_prefix or first_layer is not None or logits["first_difference"] is not None:
        status = "G1_REVIEW"
    else:
        status = "G1_PASS"
    return dict(
        status=status,
        different_prompts=prompts,
        first_greedy_mismatch=token,
        top1_matches=top1_ok,
        same_prefix_kv=same_prefix,
        first_different_layer=first_layer,
        layers=layers,
        logits=logits,
    )


def verify(out: Path) -> dict:
    """Only complete evidence and exact agreement across both comparisons earns PASS."""
    errors, pairs, validated = {}, {}, {}
    invalid = (OSError, ValueError, KeyError, TypeError, StopIteration, IndexError)
    try:
        config = json.loads((out / "config.json").read_text())
    except invalid as exc:
        return dict(status="G1_FAIL", errors={"config": str(exc)})
    for mode in ("B1", "B2", "C"):
        try:
            validated[mode] = validate_arm(out / mode, config)
        except invalid as exc:
            errors[mode] = str(exc) or "missing shadow observation"
    for other in ("B2", "C"):
        label = f"B1_vs_{other}"
        if "B1" in validated and other in validated:
            try:
                pairs[label] = compare_pair(out, other, validated)
            except invalid as exc:
                errors[label] = str(exc)
    statuses = {p["status"] for p in pairs.values()}
    if errors or len(pairs) != 2 or "G1_FAIL" in statuses:
        status = "G1_FAIL"
    else:
        status = "G1_REVIEW" if "G1_REVIEW" in statuses else "G1_PASS"
    return dict(status=status, errors=errors, comparisons=pairs, arms={k: v[1] for k, v in validated.items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    report = verify(parser.parse_args().out)
    print(json.dumps(report, indent=2, allow_nan=False))
    raise SystemExit(0 if report["status"] == "G1_PASS" else 1)
