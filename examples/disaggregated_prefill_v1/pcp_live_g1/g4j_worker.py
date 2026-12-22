# SPDX-License-Identifier: Apache-2.0
"""Measure one complete PR #19884 append across either one or two synchronous scheduler steps."""

from __future__ import annotations

from types import SimpleNamespace

import g4j_plan
from g1_split import G1
from g1_verify import require
from g1_worker import prefill_tokens, save
from g2_worker import admit, read
from g4f_probe import timing_fields
from g22_worker import G22Worker


def continuation(output, first, armed, cfg):
    """The second step must resume exactly the same running append and all its decodes."""
    rid = first.record["request"]
    peers = first.record["peers"]
    cached = output.scheduled_cached_reqs
    sizes = output.num_scheduled_tokens
    size = 2 * cfg.half
    require(
        first.armed == armed
        and first.layout.end == cfg.prefix
        and not output.scheduled_new_reqs
        and not output.scheduled_spec_decode_tokens
        and not getattr(output, "preempted_req_ids", None)
        and not getattr(cached, "resumed_req_ids", None)
        and output.total_num_scheduled_tokens == size + len(peers)
        and sizes == {rid: size, **dict.fromkeys(peers, 1)}
        and len(cached.req_ids) == len(sizes)
        and set(cached.req_ids) == set(sizes),
        "Expected the same running G4J append and one token per original peer, without preemption",
    )
    index = cached.req_ids.index(rid)
    require(
        len(cached.num_computed_tokens) == len(sizes) and cached.num_computed_tokens[index] == cfg.prefix,
        f"Expected exactly {cfg.prefix} cached tokens for the running G4J append",
    )
    return rid, [k for k in sizes if k != rid]


class G4JWorker(G22Worker):
    """Keep the scheduler and sampler intact. Only the per-step view of the prompt changes."""

    def _admit(self, output, armed, cfg):
        first = getattr(self, "_g4j_first", None)
        if first is None:
            req, peers = admit(output, armed, cfg, prompt_end=self._layout.end)
            rid = req.req_id
            # The runner may discard or mutate its new-request data before the next execute_model.
            prompt = tuple(prefill_tokens(req))
            if self._trial["chunks"] == 2:
                self._g4j_prompt = prompt
        else:
            rid, peers = continuation(output, first, armed, cfg)
            prompt = self._g4j_prompt
        return SimpleNamespace(req_id=rid, prompt_token_ids=prompt[: cfg.end]), peers

    def _mixed(self, call, output, folder, plan):
        trial = self._trial
        require(read(self._g2_root, "current") == trial, "Unexpected G4J mixed order")
        j = int(getattr(self, "_g4j_first", None) is not None)
        cfg = g4j_plan.layout(G1, trial, j)
        size = 2 * cfg.half
        extra = dict(
            **timing_fields(dict(trial, suffix=size)),
            g4=True,
            g4j=True,
            phase=trial["phase"],
            g4_candidate=trial["g4_candidate"],
            append_arm=trial["append_arm"],
            trial_index=trial["index"],
            cell=trial["cell"],
            prefix_sha256=self._signature,
            suffix=size,
            chunks=trial["chunks"],
            chunk_index=j,
            chunk_size=size,
            chunk_prefix=cfg.prefix,
            teardown_phase="resident",
            teardown_ms=0,
        )
        result = self._forward_mixed(
            call,
            output,
            g4j_plan.chunk_dir(self._g2_root, trial, j),
            plan,
            trace=True,
            extra=extra,
            layout=cfg,
            admission=self._admit,
            armed_folder=folder,
        )
        step = self._g2_step
        if step.intermediate:
            self._g4j_first = step
            # The next forward must see every page written so far, including both PCP halves.
            self._g2_prefix = step.pages
        return result

    def _reuse(self, step, req, size):
        trial, folder = self._trial, self._g2_folder
        rid = step.record["request"]
        if trial["chunks"] == 2:
            first = self._g4j_first
            require(
                first.sampled
                and first.record["committed"]
                and first.record["request"] == rid
                and set(first.record["peers"]) == set(step.record["peers"])
                and first.armed == step.armed
                and first.layout.end == step.layout.prefix
                and step.layout.end == req.num_computed_tokens == len(self._g4j_prompt),
                "Expected both G4J steps for a single complete append before reuse",
            )
            # Verify the first half again after the second forward and all follow-up decodes.
            first.check_commit()
            first.record.update(reuse_request=req.req_id, reuse_hit=req.num_computed_tokens)
        # The final step validates the complete reuse prompt and its own physical K/V writes.
        super()._reuse(step, req, size)
        if trial["chunks"] == 2:
            first.finish()
            del self._g4j_first, self._g4j_prompt
        save(folder / "worker.json", dict(trial_index=trial["index"], chunks=trial["chunks"], request=rid))
