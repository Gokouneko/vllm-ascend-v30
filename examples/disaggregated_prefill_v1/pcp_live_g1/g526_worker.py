# SPDX-License-Identifier: Apache-2.0
"""Keep a single append alive across synchronous scheduler allocations."""

from dataclasses import replace
from types import SimpleNamespace

from g1_verify import require
from g1_worker import prefill_tokens
from g2_worker import admit
from g4j_worker import continuation
from g5_sweeps import CHUNK_STEPS


def chunk_view(full, route, index, chunks):
    """Derive a per-step route without changing the request's owner or physical group."""
    require(type(chunks) is int and chunks in CHUNK_STEPS.values(), "Unsupported PCP step count")
    size, remainder = divmod(route.tokens, chunks)
    require(
        route.tokens == 2 * full.half
        and route.width in (1, 4)
        and not remainder
        and size > 0
        and size % (4 * full.block) == 0
        and 0 <= index < chunks,
        "Expected complete block-aligned PCP steps",
    )
    cfg = replace(full, half=size // 2, prefix=full.prefix + index * size)
    part = replace(route, tokens=size, shard=size // route.width)
    fields = dict(chunks=chunks, chunk_index=index, chunk_size=size, chunk_prefix=cfg.prefix)
    return cfg, part, fields


class ChunkSequence:
    """Retain the immutable prompt and the owner-side KV readback views until reuse."""

    def __init__(self, chunks):
        self.chunks = chunks
        self.steps = []
        self.prompt = None

    def admit(self, output, armed, full, cfg):
        require(armed["suffix"] == 2 * full.half, "Wrong chunked append prompt size")
        if not self.steps:
            request, peers = admit(output, armed, cfg, prompt_end=full.end)
            rid = request.req_id
            # Cached scheduler outputs no longer carry the full prompt.
            self.prompt = tuple(prefill_tokens(request))
        else:
            previous = self.steps[-1]
            require(previous.sampled and previous.intermediate and previous.record["committed"], "Unfinished PCP step")
            rid, peers = continuation(output, previous, armed, cfg)
        return SimpleNamespace(req_id=rid, prompt_token_ids=self.prompt[: cfg.end]), peers

    def verify_previous(self, last, req):
        require(
            len(self.steps) == self.chunks - 1
            and last.record["chunks"] == self.chunks
            and not last.intermediate
            and last.sampled
            and last.record["committed"]
            and last.layout.end == req.num_computed_tokens == len(self.prompt),
            "Incomplete chunked append at reuse",
        )
        # Check the earlier chunks after all writes and the subsequent decodes.
        for step in self.steps:
            step.check_commit()
            step.record.update(reuse_request=req.req_id, reuse_hit=req.num_computed_tokens)
