# SPDX-License-Identifier: Apache-2.0
"""PR #19884 mixed-step controls. Each trial sends one logical append, independent of its chunk count."""

from __future__ import annotations

import uuid
from dataclasses import replace

from g1_verify import require
from g22_plan import trial_dir

PAIRS = 8
SEED = 19884
SUFFIX = 4096


def backgrounds(chunks):
    require(type(chunks) is int and chunks in (1, 2), "G4J expects one or two scheduler steps")
    return [8, 16] if chunks == 1 else [16]


def plan(a, chunks):
    return dict(
        g3=True,
        g4j=True,
        model=str(a.model),
        port=a.link_port,
        lengths=[SUFFIX],
        backgrounds=backgrounds(chunks),
        chunks=chunks,
        pairs=PAIRS,
        nonce=uuid.uuid4().hex,
    )


def trials(spec):
    chunks = spec["chunks"]
    loads = backgrounds(chunks)
    require(
        spec["g3"] is True
        and spec["g4j"] is True
        and spec["lengths"] == [SUFFIX]
        and spec["backgrounds"] == loads
        and spec["pairs"] == PAIRS
        and not any(k.startswith("g") and k not in ("g3", "g4j") and v for k, v in spec.items()),
        "Expected the G4J append schedule",
    )
    result = []
    for pair in range(PAIRS + 1):
        visit, stream = divmod(max(0, pair - 1), 2)
        # Each input sees both orders twice per deployment. The first split warms H.
        order = ("C", "B1") if not pair or (visit + stream) % 2 == 0 else ("B1", "C")
        for n in loads if pair % 2 == 0 else loads[::-1]:
            for mode in order:
                label = "E" if mode == "C" else "B1"
                result.append(
                    dict(
                        index=len(result),
                        cell=loads.index(n),
                        background=n,
                        pair=pair,
                        mode=mode,
                        chunks=chunks,
                        suffix=SUFFIX,
                        g4c_stream=stream + 1,
                        phase="timing" if pair else "warmup",
                        g4f_arm=label,
                        append_arm=label,
                        g4_candidate="OM",
                        accuracy_only=False,
                    )
                )
    return result


def chunk_dir(root, trial, j):
    require(0 <= j < trial["chunks"], "Invalid G4J chunk directory")
    return trial_dir(root, trial) / f"chunk-{j}"


def layout(cfg, trial, j):
    chunks = trial["chunks"]
    size, rem = divmod(trial["suffix"], chunks)
    require(
        chunks in (1, 2) and 0 <= j < chunks and not rem and size > 0 and size % (2 * cfg.block) == 0,
        "G4J needs equal block-aligned chunks and shards",
    )
    return replace(cfg, prefix=cfg.prefix + j * size, half=size // 2)
