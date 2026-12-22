# SPDX-License-Identifier: Apache-2.0
"""Serve multiple real PCP appends on one helper with one immutable prefix and one HCCL link."""

from __future__ import annotations

import json
import time
from contextlib import nullcontext
from pathlib import Path

from g1_link import link
from g1_verify import require
from g2_transport import counters, helper_append, prepare_helper
from g3_plan import layout_for, suite_trials, suite_wire
from g21_runtime import HotTransfer
from g22_plan import trial_dir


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
    plan = json.loads((root / "g22.json").read_text())
    sequence = suite_trials(plan)
    live_admission = plan.get("g4h") or plan.get("g4i")
    if plan.get("g3"):
        require(request["g3_trials"] == len(sequence), "G3 worker and helper trial count mismatch")
    state = worker_state(worker)
    model = worker.model_runner.get_model()
    deadline = time.monotonic() + max(3600, 45 * request.get("g3_trials", 0)) - 60
    seen = set()
    start = time.monotonic_ns()
    with torch.inference_mode(), link(1, port, suite_wire(G1, sequence)) as transfer:
        chunk_helper = None
        if plan.get("g4j"):
            import g4j_plan
            from g4j_helper import ChunkHelper

            rehearsal = g4j_plan.layout(G1, sequence[0], 0)
        else:
            rehearsal = layout_for(G1, sequence[0])
        prefixes, warm = prepare_helper(worker, model, transfer, rehearsal, rehearse=True)
        signature = warm["prefix_sha256"]
        if plan.get("g4j"):
            chunk_helper = ChunkHelper(worker, worker_state, model, transfer, prefixes, signature, G1)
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
        table = None
        for trial in sequence:
            if trial["mode"] == "B1":
                continue
            if chunk_helper is not None:
                chunk_helper.run(root, trial, deadline)
                continue
            folder = trial_dir(root, trial)
            entry = _wait(root, folder / "entry.json", deadline)
            layout = layout_for(G1, trial)
            require(entry.get("layout") == trial.get("layout"), "D and H selected different partitions")
            for key in ("g32_label", "g33_label", "g34_label", "phase", "g4_candidate", "append_arm", "search_index"):
                if live_admission and key == "append_arm":
                    continue  # The helper recomputes the physical arm below.
                require(entry.get(key) == trial.get(key), f"D and H selected different {key} values")
            probe = None
            if live_admission:
                import g4h_runtime
                from g4f_probe import TimingProbe

                if g4h_runtime.check_entry(entry, trial, layout):
                    probe = TimingProbe(model, layout, trial["background"], "H", entry)
            elif plan.get("g4f") or plan.get("g4g"):
                from g4f_probe import TimingProbe

                require(entry["g4f_arm"] == trial["g4f_arm"], "Wrong frozen timing arm")
                probe = TimingProbe(model, layout, trial["background"], "H", entry)
            elif plan.get("g4e"):
                from g4e_probe import SplitProbe

                require(entry["scan_index"] == trial["scan_index"], "Wrong G4E scan trial")
                probe = SplitProbe(model, layout, trial["background"], "H", entry, root)
            elif plan.get("g4d"):
                import g4d_plan
                from g4b_probe import RowProbe

                n, suffix, arm = trial["background"], trial["suffix"], trial["append_arm"]
                require(
                    entry.get("g4d") is True
                    and entry.get("accuracy_only") is True
                    and entry.get("row_plan") == g4d_plan.geometry("D", n, suffix, arm),
                    "Inconsistent G4D local execution",
                )
                rows = g4d_plan.geometry("H", n, suffix, arm)
                probe = RowProbe(model, layout, n, "H", entry, rows, frozen=True)
            elif plan.get("g4c"):
                import g4c_plan
                from g4b_probe import RowProbe

                n, suffix = trial["background"], trial["suffix"]
                require(
                    entry.get("accuracy_only") is trial["accuracy_only"]
                    and entry.get("row_plan") == g4c_plan.geometry("D", n, suffix),
                    "D and H disagree on G4C accuracy capture or D projection heights",
                )
                rows = g4c_plan.geometry("H", n, suffix)
                probe = RowProbe(model, layout, n, "H", entry, rows, frozen=True)
            elif "append_arm" in trial:
                from g4a_probe import AppendProbe

                require(entry.get("accuracy_only") and entry["phase"] == "trace", "Unexpected G4A timing trial")
                if "search_index" in trial:
                    from g4b_plan import geometry
                    from g4b_probe import RowProbe

                    rows = geometry(root, trial, "H", signature, layout.layers)
                    probe = RowProbe(model, layout, trial["background"], "H", entry, rows)
                else:
                    probe = AppendProbe(model, layout, trial["background"], "H", trial["append_arm"])
            if "g4_candidate" in trial:
                expected = trial["g4_candidate"] if entry["mode"] == "C" else "B1"
                require(entry["g4_label"] == expected, "Unexpected G4R projection or MLP mode")
            if plan.get("g3"):
                require(
                    entry["suffix"] == 2 * layout.half
                    and entry["cell"] == trial["cell"]
                    and len(entry["peers"]) == trial["background"],
                    "D and H selected different G3 shapes",
                )
            require(
                entry["trial_index"] == trial["index"]
                and entry["prefix_sha256"] == signature
                and entry["request"]
                and entry["request"] not in seen
                and entry["prompt_sha256"]
                and entry["suffix_ids_sha256"],
                "Wrong G2.2 trial, repeated request or different prefix",
            )
            seen.add(entry["request"])
            if trial["mode"] == "AUTO":
                from g4_runtime import check_entry, extend, read_profile, ticket

                if live_admission:
                    if entry["mode"] == "B1":
                        continue
                else:
                    if table is None:
                        table = read_profile(root, plan, signature)
                    if not check_entry(entry, trial, table, layout):
                        continue
                extend(transfer, layout)
                save(folder / "accepted.json", ticket(entry))
            require(entry["mode"] == "C", "Expected PCP before entering HCCL")
            initial = counters(transfer)
            hot = HotTransfer(transfer)
            ids = hot(0, (layout.half,))
            begin = time.monotonic_ns()
            with probe.installed() if probe is not None else nullcontext():
                token_hash, counts = helper_append(worker, model, hot, prefixes, layout, entry, ids)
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
                    **({"projection_probe": probe.finish()} if probe is not None else {}),
                    **({"layout": trial["layout"]} if "layout" in trial else {}),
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
