# SPDX-License-Identifier: Apache-2.0
"""Retain both halves of a completed PCP chunk on H for the same request only."""

from __future__ import annotations

import time

import torch
from g1_verify import require
from g2_transport import counters, helper_append
from g4f_probe import TimingProbe
from g4j_plan import chunk_dir, layout
from g21_runtime import HotTransfer
from g22_helper import _wait
from g22_plan import trial_dir


class ChunkHistory:
    """Serve each layer in causal order: warm prefix, previous D/H, current D, then local H."""

    def __init__(self, transfer, prefixes, cfg, previous, *, retain):
        self.transfer = transfer
        self.prefixes = prefixes
        self.cfg = cfg
        self.start = cfg.middle
        self.previous = previous
        self.retain = retain
        self.saved = []
        self.owner = None
        self.index = 0
        base = cfg.prefix - (2 * cfg.half if previous else 0)
        require(
            len(prefixes) == cfg.layers
            and all(tuple(kv.shape) == cfg.shape(base) for kv in prefixes)
            and (not previous or len(previous) == cfg.layers)
            and all(len(pair) == 2 and all(tuple(kv.shape) == cfg.shape(cfg.half) for kv in pair) for pair in previous)
            and not (previous and retain),
            "Inconsistent G4J chunk history",
        )

    def __call__(self, src, shape, payload=None):
        cfg = self.cfg
        require(self.index < cfg.layers, "Excess G4J layer")
        if src == 0:
            require(
                self.owner is None and payload is None and tuple(shape) == cfg.shape(self.start),
                "Out-of-order G4J history request",
            )
            prior = self.previous[self.index] if self.previous else ()
            self.owner = self.transfer(0, cfg.shape(cfg.half))
            return torch.cat((self.prefixes[self.index], *prior, self.owner), dim=1)
        require(
            src == 1 and self.owner is not None and payload is not None and tuple(shape) == cfg.shape(cfg.half),
            "Out-of-order G4J helper K/V",
        )
        result = self.transfer(1, shape, payload)
        if self.retain:
            # Transfer allocates a fresh receive buffer. SplitLayers stacks a fresh local K/V pair.
            self.saved.append((self.owner, payload))
        self.owner = None
        self.index += 1
        return result


def check_entry(entry, trial, cfg, j, signature):
    size, n = 2 * cfg.half, trial["background"]
    peers = frozenset(entry["peers"])
    require(
        entry["mode"] == trial["mode"] == "C"
        and entry["trial_index"] == trial["index"]
        and entry["cell"] == trial["cell"]
        and entry["chunks"] == trial["chunks"]
        and entry["chunk_index"] == j
        and entry["chunk_prefix"] == cfg.prefix
        and entry["chunk_size"] == entry["suffix"] == size
        and entry["scheduled"] == n + size
        and len(peers) == len(entry["peers"]) == n
        and entry["request"]
        and entry["request"] not in peers
        and entry["prefix_sha256"] == signature
        and entry["prompt_sha256"]
        and entry["suffix_ids_sha256"],
        "Wrong G4J request, chunk or schedule",
    )
    require(
        entry["phase"] == trial["phase"]
        and entry["g4_candidate"] == trial["g4_candidate"] == "OM"
        and entry.get("g4_label", "OM") == "OM"
        and entry["g4f_arm"] == entry["append_arm"] == trial["g4f_arm"] == trial["append_arm"] == "E"
        and entry.get("layout") is None,
        "Wrong G4J split arm",
    )
    return entry["request"], entry["prompt_sha256"], peers


class ChunkHelper:
    def __init__(self, worker, worker_state, model, transfer, prefixes, signature, cfg):
        self.worker = worker
        self.worker_state = worker_state
        self.state = worker_state(worker)
        self.model = model
        self.transfer = transfer
        self.prefixes = prefixes
        self.signature = signature
        self.cfg = cfg
        self.seen = set()

    def run(self, root, trial, deadline):
        from g1_helper import save

        previous, identity = (), None
        for j in range(trial["chunks"]):
            folder = chunk_dir(root, trial, j)
            entry = _wait(root, folder / "entry.json", deadline)
            cfg = layout(self.cfg, trial, j)
            current = check_entry(entry, trial, cfg, j, self.signature)
            if j == 0:
                require(entry["request"] not in self.seen, "Repeated G4J request")
                self.seen.add(entry["request"])
                identity = current
            else:
                require(current == identity, "G4J changed request, prompt or peers between chunks")

            probe = TimingProbe(self.model, cfg, trial["background"], "H", entry)
            initial = counters(self.transfer)
            hot = HotTransfer(self.transfer)
            history = ChunkHistory(hot, self.prefixes, cfg, previous, retain=j + 1 < trial["chunks"])
            ids = hot(0, (cfg.half,))
            begin = time.monotonic_ns()
            with probe.installed():
                token_hash, counts = helper_append(
                    self.worker, self.model, hot, self.prefixes, cfg, entry, ids, history=history
                )
            forward_ms = (time.monotonic_ns() - begin) / 1e6
            previous = history.saved
            require(self.state == self.worker_state(self.worker), "Helper model or default group changed")
            save(
                folder / "helper.json",
                dict(
                    **self.state,
                    **counters(self.transfer, initial),
                    request=entry["request"],
                    prompt_sha256=entry["prompt_sha256"],
                    token_sha256=token_hash,
                    counts=counts,
                    forward_ms=forward_ms,
                    trial_index=trial["index"],
                    prefix_sha256=self.signature,
                    broadcasts=hot.trace,
                    projection_probe=probe.finish(),
                    chunk_index=j,
                    chunk_prefix=cfg.prefix,
                    chunks=trial["chunks"],
                    chunk_size=2 * cfg.half,
                ),
            )
        save(
            trial_dir(root, trial) / "helper.json",
            dict(trial_index=trial["index"], chunks=trial["chunks"], request=entry["request"]),
        )
