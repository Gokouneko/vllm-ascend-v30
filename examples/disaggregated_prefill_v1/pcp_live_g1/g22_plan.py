# SPDX-License-Identifier: Apache-2.0
"""Fixed, order-balanced trials with independent vLLM cache namespaces."""

from __future__ import annotations

import hashlib

from g1_verify import require


def trials(pairs):
    require(type(pairs) is int and pairs in (2, 4, 6, 8), "Expected 2, 4, 6 or 8 matched pairs")
    rows = []
    for pair in range(pairs + 1):
        # First exercise both implementations outside the measured pairs.
        for mode in ("B1", "C") if pair % 2 else ("C", "B1"):
            rows.append(dict(index=len(rows), mode=mode, pair=pair))
    return rows


def trial_dir(root, trial):
    return root / f"{trial['index']:02d}" / trial["mode"]


def cache_salt(root_nonce, index):
    return hashlib.sha256(f"g22-{root_nonce}-{index}".encode()).hexdigest()


def protocol(cfg, pairs):
    from g2_transport import wire

    single = wire(cfg)
    # Only the first C pays for the immutable prefix and the acknowledgement.
    boundary = cfg.layers + 1
    return single[:boundary] + single[boundary:] * (len(trials(pairs)) // 2)
