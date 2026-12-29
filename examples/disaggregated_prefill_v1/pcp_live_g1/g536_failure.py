# SPDX-License-Identifier: Apache-2.0
"""Extract shareable G5.36 memory evidence from one eager or graph deployment."""

import argparse
import json
import re
from pathlib import Path

_LIMIT = 1 << 20
_SLOTS = ("native1", "native2", "warm1", "warm2", "pcp1", "pcp2", "audit", "drain")
_SIZE = r"(\d{1,12}(?:\.\d{1,8})?)\s*(GiB|MiB|KiB|bytes?|B)\b"
_MULTIPLIER = {"gib": 1024, "mib": 1, "kib": 1 / 1024, "byte": 2**-20, "bytes": 2**-20, "b": 2**-20}
_PREEMPTION = re.compile(
    r"\b(?:is|was|been|being) preempted\b|\bpreempting request\b|"
    r"\b(?:num_preemptions|total_cumulative_preemption_cnt)\s*[:=]\s*[1-9]\d*\b",
    re.I,
)
_GUARD = "Expected a single complete new append with active decodes and no preemption"


def _metadata(path):
    try:
        with path.open("rb") as f:
            data = f.read(_LIMIT + 1)
        obj = json.loads(data) if len(data) <= _LIMIT else None
        return obj if isinstance(obj, dict) else {}
    except (OSError, ValueError, RecursionError):
        return {}


def _current(folder, devices):
    trial = _metadata(folder / "summary.json").get("current")
    if not isinstance(trial, dict):
        return {}
    current = {}
    for key in ("index", "owner", "background", "suffix"):
        value = trial.get(key)
        if type(value) is int and 0 <= value < 65536 and (key != "owner" or value in devices):
            current[key] = value
    if trial.get("slot") in _SLOTS:
        current["slot"] = trial["slot"]
    return current


def _log_samples(path):
    # Startup has the allocator geometry. The failure normally appears near the end.
    try:
        with path.open("rb") as f:
            size = f.seek(0, 2)
            if size > 2 * _LIMIT:
                f.seek(0)
                yield f.read(_LIMIT).decode("utf-8", errors="replace")
                f.seek(size - _LIMIT)
                yield f.read(_LIMIT).decode("utf-8", errors="replace")
            else:
                f.seek(0)
                yield f.read(size).decode("utf-8", errors="replace")
    except OSError:
        return


def _worker(path, device, role):
    # vLLM sees local device 0 on every service. Use the launcher's physical device.
    row = dict(device=device, role=role, oom=False, log_available=False)
    for text in _log_samples(path):
        if not text:
            continue
        row["log_available"] = True
        blocks = re.search(r"\b(?:num_blocks|GPU blocks)\s*[:=]\s*(\d{1,9})\b", text, re.I)
        if blocks:
            row["kv_blocks"] = int(blocks[1])
        elif "kv_blocks" not in row:
            tokens = re.search(r"\b[GN]PU KV cache size:\s*([0-9][0-9,]{0,12}) tokens\b", text, re.I)
            if tokens:
                count = int(tokens[1].replace(",", ""))
                if count % 128 == 0:  # G5.36 uses 128-token blocks.
                    row["kv_blocks"] = count // 128

        if _PREEMPTION.search(text):
            row["preemption_hint"] = "logged"
        elif _GUARD in text:
            # This guard also fails on incomplete appends or missing background decodes.
            row.setdefault("preemption_hint", "mixed_step_guard")

        # A collective can report OOM on a peer of the failing rank. HCCL
        # does not provide the allocator's requested/free byte counts here.
        if re.search(r"\bHCCL error\s*:\s*out of memory\b", text, re.I):
            row["oom"] = True
            row["hccl_oom"] = True
        if "requested_mib" in row:
            continue
        for match in re.finditer(r"\bNPU out of memory\b", text, re.I):
            row["oom"] = True
            message = text[match.end() : match.end() + 768]
            request = re.match(r"[.:\s]*Tried to allocate\s+" + _SIZE, message, re.I)
            if request:
                row["requested_mib"] = float(request[1]) * _MULTIPLIER[request[2].lower()]
                free = re.search(_SIZE + r"\s+free\b", message.split(")", 1)[0], re.I)
                if free:
                    row["free_mib"] = float(free[1]) * _MULTIPLIER[free[2].lower()]
                break
    return row


def _valid_devices(devices, p_device):
    return (
        isinstance(devices, (tuple, list))
        and len(devices) == 4
        and all(type(d) is int and 0 <= d < 65536 for d in [*devices, p_device])
        and len({*devices, p_device}) == 5
    )


def failure_context(folder, devices, p_device):
    """Return only fixed labels and numeric measurements, never request or log text."""
    if not _valid_devices(devices, p_device):
        return dict(current={}, workers=[])
    folder = Path(folder)
    current = _current(folder, devices)
    workers = []
    for device in devices:
        role = "decoder" if "owner" not in current else "owner" if device == current["owner"] else "helper"
        workers.append(_worker(folder / f"d{device}.log", device, role))
    workers.append(_worker(folder / "prefiller.log", p_device, "prefiller"))
    return dict(current=current, workers=workers)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="A single G5.36 deployment directory")
    folder = parser.parse_args().folder
    plan = _metadata(folder / "plan.json")
    devices, p_device = plan.get("devices"), plan.get("p_device")
    if not _valid_devices(devices, p_device):
        parser.error("Missing or invalid G5.36 deployment plan")
    print(json.dumps(failure_context(folder, devices, p_device), indent=2))


if __name__ == "__main__":
    main()
