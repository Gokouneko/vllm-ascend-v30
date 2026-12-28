# SPDX-License-Identifier: Apache-2.0
"""Keep one HCCL communicator per physical group on a G5.10 worker."""

from __future__ import annotations

import time
from contextlib import ExitStack, contextmanager

from g1_verify import require
from g5_link import check_route, fresh_wire, open_comm


class ResidentGroups:
    """Serial trials borrow a physical communicator. Logical ranks, KV and counters stay trial-local."""

    def __init__(self, device):
        self.device = device
        self._idle = {}
        self._created = set()
        self._busy = False
        self._closed = False

    @contextmanager
    def link(self, route, trial, cfg):
        key = tuple(route.members)
        variant, index, port = trial["variant"], trial["index"], trial["port"]
        check_route(route, self.device, port, cfg)
        require(not self._closed and not self._busy, "Closed or overlapping G5.10 link")
        require(variant in ("inline", "resident", "drain"), "Unknown G5.10 link variant")
        reused = variant != "inline" and key in self._idle
        if trial.get("prepare_only") is True:
            require(variant == "resident" and reused, "G5.34 standby requires an existing communicator")
        if variant != "inline" and not reused:
            require(
                variant == "resident" and trial["warmup"] and key not in self._created,
                "Only the first G5.10 warm-up can create a resident group",
            )
            self._created.add(key)

        self._busy = True
        try:
            start = time.monotonic_ns()
            with ExitStack() as cleanup:
                if reused:
                    created, comm = self._idle.pop(key)
                else:
                    created, comm = index, open_comm(route, self.device, port)
                # Failed validation, interrupted transfers and incomplete wires all invalidate this handle.
                cleanup.callback(comm.close)
                wire = fresh_wire(comm, route, self.device, cfg)
                wire.lifecycle = dict(
                    variant=variant,
                    created_trial=created,
                    reused=reused,
                    setup_ms=(time.monotonic_ns() - start) / 1e6,
                )
                yield wire
                end = time.monotonic_ns()
                require(not self._closed, "Worker shut down during G5.10 transfer")
                if trial.get("prepare_only") is True:
                    from g534_worker import check_prepared_link

                    check_prepared_link(trial, wire)
                else:
                    wire.finish()
                if variant == "resident":
                    self._idle[key] = (created, comm)
                    cleanup.pop_all()
            wire.lifecycle.update(closed=variant != "resident", release_ms=(time.monotonic_ns() - end) / 1e6)
        finally:
            self._busy = False

    def close(self):
        """Successful runs drain every group explicitly. Close any remaining groups on early shutdown."""
        self._closed = True
        with ExitStack() as cleanup:
            for key in sorted(self._idle):
                _, comm = self._idle.pop(key)
                cleanup.callback(comm.close)
