# SPDX-License-Identifier: Apache-2.0
"""G2.1 arm selection and timing. No extra stream synchronizations on the measured forward."""

from __future__ import annotations

import json
import time

from g1_verify import require

LABELS = ("B1", "C0", "C1", "C2", "B2")
DEFERRED = ("C1", "C2")


def mode_for(label):
    require(label in LABELS, f"Unknown G2.1 arm {label}")
    return "C" if label.startswith("C") else "B1"


def arm_label(folder):
    plan = folder / "g21.json"
    if not plan.is_file():
        return None
    label = json.loads(plan.read_text())["label"]
    require(mode_for(label) == folder.name and folder.parent.name == label, "G2.1 arm and working directory differ")
    return label


class HotTransfer:
    """Trace the existing blocking calls on one endpoint, excluding warmup and file polling."""

    def __init__(self, channel):
        self.channel = channel
        self.trace = dict(wall_ms=[], exchange_ms=[])

    def __getattr__(self, name):
        return getattr(self.channel, name)

    def __call__(self, src, shape, payload=None):
        previous = self.channel.exchange_ms
        start = time.monotonic_ns()
        result = self.channel(src, shape, payload)
        self.trace["wall_ms"].append((time.monotonic_ns() - start) / 1e6)
        self.trace["exchange_ms"].append(self.channel.exchange_ms - previous)
        return result


def wait_for_release(folder, label, request):
    """Hold the idle H endpoint until D observes the isolated third turn, with no outstanding HCCL work."""
    path = folder / "release.json"
    deadline = time.monotonic() + 540
    while not path.is_file():
        if (folder / "skipped.json").is_file():
            raise RuntimeError("D aborted before the G2.1 release")
        if time.monotonic() >= deadline:
            raise TimeoutError("No release for the deferred G2.1 link")
        time.sleep(0.01)
    release = json.loads(path.read_text())
    require(
        release["label"] == label and release["request"] == request and release["reuse_request"],
        "Release does not identify this append and reuse",
    )
    return release["reuse_request"]
