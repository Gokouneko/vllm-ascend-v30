# SPDX-License-Identifier: Apache-2.0
"""Serve multiple real PCP appends on one helper with one immutable prefix and one HCCL link."""

from __future__ import annotations

import json
import time
from pathlib import Path

from g1_link import link
from g1_verify import require
from g2_transport import counters, helper_append, prepare_helper
from g21_runtime import HotTransfer
from g22_plan import protocol, trial_dir, trials


def _wait(root, path, deadline):
    """Keep H out of HCCL until D has admitted the next split or requested shutdown."""
    deadline = min(deadline, time.monotonic() + 540)
    while True:
        if (root / "skipped.json").is_file():
            raise RuntimeError("D aborted the G2.2 sequence")
        if path.is_file():
            return json.loads(path.read_text())
        if time.monotonic() >= deadline:
            raise TimeoutError(f"Timed out waiting for {path.relative_to(root)}")
        time.sleep(0.001)


def run_helper(worker, request, port, worker_state):
    import torch
    from g1_helper import save
    from g1_split import G1

    root = Path.cwd()
    pairs = json.loads((root / "g22.json").read_text())["pairs"]
    state = worker_state(worker)
    model = worker.model_runner.get_model()
    deadline = time.monotonic() + 3540
    seen = set()
    start = time.monotonic_ns()
    with torch.inference_mode(), link(1, port, protocol(G1, pairs)) as transfer:
        prefixes, warm = prepare_helper(worker, model, transfer, G1, rehearse=True)
        signature = warm["prefix_sha256"]
        save(
            root / "warm_helper.json",
            dict(
                **state,
                **counters(transfer),
                **warm,
                request=request["request"],
                warm_ms=(time.monotonic_ns() - start) / 1e6,
            ),
        )
        for trial in trials(pairs):
            if trial["mode"] != "C":
                continue
            folder = trial_dir(root, trial)
            entry = _wait(root, folder / "entry.json", deadline)
            require(
                entry["mode"] == "C"
                and entry["trial_index"] == trial["index"]
                and entry["prefix_sha256"] == signature
                and entry["request"]
                and entry["request"] not in seen
                and entry["prompt_sha256"]
                and entry["suffix_ids_sha256"],
                "Wrong G2.2 trial, repeated request or different prefix",
            )
            seen.add(entry["request"])
            initial = counters(transfer)
            hot = HotTransfer(transfer)
            ids = hot(0, (G1.half,))
            begin = time.monotonic_ns()
            token_hash, counts = helper_append(worker, model, hot, prefixes, G1, entry, ids)
            forward_ms = (time.monotonic_ns() - begin) / 1e6
            require(state == worker_state(worker), "Helper model or default group changed")
            save(
                folder / "helper.json",
                dict(
                    **state,
                    **counters(transfer, initial),
                    request=entry["request"],
                    prompt_sha256=entry["prompt_sha256"],
                    token_sha256=token_hash,
                    counts=counts,
                    forward_ms=forward_ms,
                    trial_index=trial["index"],
                    prefix_sha256=signature,
                    broadcasts=hot.trace,
                ),
            )
        release = _wait(root, root / "release.json", deadline)
        require(release["request"] == request["request"] and release["reuse_request"], "Wrong G2.2 release")
        teardown_start = time.monotonic_ns()
    end = time.monotonic_ns()
    require(state == worker_state(worker), "Helper model or default group changed")
    return dict(
        **state,
        **counters(transfer),
        request=request["request"],
        prefix_sha256=signature,
        release_request=release["reuse_request"],
        teardown_start_ns=teardown_start,
        teardown_end_ns=end,
        teardown_ms=(end - teardown_start) / 1e6,
    )
