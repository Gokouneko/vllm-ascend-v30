# SPDX-License-Identifier: Apache-2.0
"""Recheck each independently primed decoder prefix before using one resident H prefix."""

from __future__ import annotations

import time

from g1_link import link
from g1_split import G1, attention_layers
from g1_verify import require
from g1_worker import owner_state, save
from g2_transport import counters, warm_owner
from g2_worker import G2Worker, layout_checks, read
from g3_plan import layout_for, suite_trials, suite_wire
from g22_plan import trial_dir


class G22Worker(G2Worker):
    """Alternate the native and split paths within one synchronous D process."""

    def _configure(self, folder):
        self._suite = read(folder, "g22")
        self._sequence = suite_trials(self._suite)
        self._select(0)

    def _select(self, index):
        self._trial = self._sequence[index]
        self._g2_folder = trial_dir(self._g2_root, self._trial)
        self._layout = layout_for(G1, self._trial)
        self._g2_plan = dict(model=self._suite["model"], port=self._suite["port"], mode=self._trial["mode"])
        self._g2_plan["background"] = self._trial["background"] if self._suite.get("g3") else self._suite["background"]
        if self._trial.get("suffix", 4096) != 4096:
            self._g2_plan["suffix"] = self._trial["suffix"]
        if "g4c_stream" in self._trial:
            self._g2_plan["g4c_stream"] = self._trial["g4c_stream"]

    def _connect(self, state, request):
        ready = read(self._g2_root, "ready")
        require(
            ready["helper_model"] and ready["model"] == state["model"] and ready["visible"] != state["visible"],
            "Expected an independent resident H",
        )
        self._g2_state = state
        self._first_request = request
        message = dict(request=request, model=state["model"], g2_warm=True, g22=True)
        if self._suite.get("g3"):
            message["g3_trials"] = len(self._sequence)
        save(self._g2_root / "open.json", message)
        self._g2_channel = self._g2_stack.enter_context(link(0, self._suite["port"], suite_wire(G1, self._sequence)))

    def _warm(self, folder, plan, model, request, metadata):
        require(read(self._g2_root, "current") == self._trial, "Unexpected G2.2 prime order")
        state = owner_state(self, plan["model"])
        layers = attention_layers(model, G1)
        pages = layout_checks.check_prime(metadata, layers, G1)
        first = self._trial["index"] == 0
        start = time.monotonic_ns()
        if first:
            self._connect(state, request)
        require(state == self._g2_state, "D changed between trials")
        # New cache_salt, new session and possibly different physical pages. Only bytes can authorize reuse.
        channel = self._g2_channel if first else None
        signature = warm_owner(channel, layers, pages, G1)
        if first:
            deadline = time.monotonic() + 30
            while not (self._g2_root / "warm_helper.json").is_file():
                if time.monotonic() >= deadline:
                    raise TimeoutError("Missing H prefix evidence")
                time.sleep(0.005)
            peer = read(self._g2_root, "warm_helper")
            require(peer["request"] == request and peer["prefix_sha256"] == signature, "Initial D/H prefix mismatch")
            self._signature = signature
        require(signature == self._signature, "Freshly primed KV differs from the retained H prefix")
        self._g2_prefix = pages.clone()
        save(
            folder / "warm.json",
            dict(
                **state,
                **counters(channel),
                mode=plan["mode"],
                request=request,
                source_request=self._first_request,
                trial_index=self._trial["index"],
                prefix_sha256=signature,
                warm_ms=(time.monotonic_ns() - start) / 1e6,
            ),
        )

    def _mixed(self, call, output, folder, plan):
        require(read(self._g2_root, "current") == self._trial, "Unexpected G2.2 mixed order")
        extra = dict(
            trial_index=self._trial["index"], prefix_sha256=self._signature, teardown_phase="resident", teardown_ms=0
        )
        if self._suite.get("g3"):
            extra.update(cell=self._trial["cell"], suffix=self._trial["suffix"])
        if self._suite.get("g31"):
            extra["layout"] = self._trial["layout"]
        live_admission = self._suite.get("g4h") or self._suite.get("g4i")
        if live_admission or any(
            self._suite.get(v) for v in ("g4", "g4r", "g4a", "g4b", "g4c", "g4d", "g4e", "g4f", "g4g")
        ):
            extra["g4"] = True
        if extra.get("g4") and self._suite.get("accuracy_only"):
            extra["accuracy_only"] = True
        if live_admission and self._trial["mode"] == "AUTO":
            require("accuracy_only" not in extra, "Live timing trials cannot collect accuracy traces")
            extra["g4h"] = True
        elif self._suite.get("g4f") or self._suite.get("g4g") or live_admission:
            from g4f_probe import timing_fields

            require("accuracy_only" not in extra, "Timing trials cannot collect accuracy traces")
            extra.update(timing_fields(self._trial))
        elif self._suite.get("g4e"):
            import g4e_plan

            trial = self._trial
            extra.update(g4e=True, scan_index=trial["scan_index"])
            if trial["mode"] == "C":
                extra["row_plan"] = g4e_plan.geometry("D", trial["background"], trial["suffix"], trial["append_arm"])
        elif self._suite.get("g4d"):
            import g4d_plan

            trial = self._trial
            require(trial["phase"] == "trace" and trial["accuracy_only"] is True, "Expected G4D trace")
            extra["g4d"] = True
            if trial["mode"] == "C":
                extra["row_plan"] = g4d_plan.geometry("D", trial["background"], trial["suffix"], trial["append_arm"])
        elif self._suite.get("g4c"):
            import g4c_plan

            trial = self._trial
            require(
                trial["phase"] in ("trace", "warmup", "timing")
                and trial["accuracy_only"] is (trial["phase"] == "trace")
                and trial["append_arm"] == ("L" if trial["mode"] == "C" else "B1")
                and "search_index" not in trial,
                "Invalid G4C phase or arm",
            )
            extra["accuracy_only"] = trial["accuracy_only"]
            if trial["mode"] == "C":
                extra["row_plan"] = g4c_plan.geometry("D", trial["background"], trial["suffix"])
        elif self._suite.get("g4b"):
            from g4b_plan import geometry

            extra["search_index"] = self._trial["search_index"]
            if self._trial["mode"] == "C":
                extra["row_plan"] = geometry(self._g2_root, self._trial, "D", self._signature, self._layout.layers)
        for key in ("g32_label", "g33_label", "g34_label", "phase", "g4_candidate", "append_arm"):
            if key in self._trial:
                extra[key] = self._trial[key]
        return self._forward_mixed(call, output, folder, plan, trace=True, extra=extra, layout=self._layout)

    def _reuse(self, step, req, size):
        require(read(self._g2_root, "current") == self._trial, "Unexpected G2.2 reuse order")
        if step.tail is not None:
            version = "g4" if "g4_label" in step.record else "g34"
            step.record[version]["tail"] = step.tail.finish()
        step.verify_reuse(req, size)
        # The next session must supply its own physical pages, even when every prefix byte matches.
        del self._g2_prefix
        following = self._trial["index"] + 1
        if following < len(self._sequence):
            self._select(following)
            return
        # All measured streams have drained. Only this final reuse pays the one-off teardown.
        save(self._g2_root / "release.json", dict(request=self._first_request, reuse_request=req.req_id))
        start = time.monotonic_ns()
        self._g2_stack.close()
        end = time.monotonic_ns()
        require(owner_state(self, self._suite["model"]) == self._g2_state, "D changed during cleanup")
        save(
            self._g2_root / "worker.json",
            dict(
                **self._g2_state,
                **counters(self._g2_channel),
                request=self._first_request,
                prefix_sha256=self._signature,
                release_request=req.req_id,
                teardown_start_ns=start,
                teardown_end_ns=end,
                teardown_ms=(end - start) / 1e6,
            ),
        )
        self._g2_channel = None
        self._g2_done = True
