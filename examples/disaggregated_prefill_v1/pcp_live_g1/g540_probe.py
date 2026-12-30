# SPDX-License-Identifier: Apache-2.0
"""Bind real helper traffic to a single cached decode step on both G5.40 arms."""

import json
import time

from g1_verify import digest, require
from g2_verify import _identity
from g5_plan import save
from g540_client import helper_prompt


class HelperProbe:
    """Observe one loaded helper. Leave unrelated wake requests untouched."""

    def __init__(self, folder, trial, device):
        self.path = folder / f"g540-{device}.json"
        self.armed = folder / "armed.json"
        self.device = device
        self.trial = trial
        self.load = trial["helper_load"]
        prompts = [helper_prompt(trial["seed"], device, i) for i in range(self.load)]
        self.expected = {digest(prompt): i for i, prompt in enumerate(prompts)}
        require(self.load > 0 and len(self.expected) == self.load, "Missing or duplicate G5.40 helper prompts")
        self.bound = {}
        self.steps = 0
        self.record = None

    def observe(self, output, prefill_tokens):
        if self.record is not None:
            return False
        finished = getattr(output, "finished_req_ids", None) or ()
        require(not any(r in finished for r in self.bound.values()), "G5.40 helper stream drained before append")
        if output.scheduled_new_reqs:
            for req in output.scheduled_new_reqs:
                ids = prefill_tokens(req)
                if ids is None:
                    continue
                index = self.expected.get(digest(list(ids)))
                if index is not None:
                    require(
                        index not in self.bound and req.req_id not in self.bound.values(),
                        "Ambiguous G5.40 helper admission",
                    )
                    self.bound[index] = req.req_id
            return False

        if len(self.bound) != self.load:
            return False
        cached = output.scheduled_cached_reqs
        sizes = output.num_scheduled_tokens
        if (
            sizes != {r: 1 for r in self.bound.values()}
            or len(cached.req_ids) != self.load
            or set(cached.req_ids) != set(sizes)
            or getattr(output, "total_num_scheduled_tokens", self.load) != self.load
            or getattr(output, "scheduled_spec_decode_tokens", None)
            or getattr(output, "preempted_req_ids", None)
            or getattr(cached, "resumed_req_ids", None)
        ):
            return False
        if not self.armed.is_file():
            self.steps += 1
            return False
        require(self.steps > 0, "No prior complete G5.40 helper decode")
        self.record = dict(
            index=self.trial["index"],
            mode=self.trial["mode"],
            seed=self.trial["seed"],
            device=self.device,
            requests=[dict(request=self.bound[i], prompt_sha256=key) for key, i in self.expected.items()],
            cached_ids=list(cached.req_ids),
            scheduled=dict(sizes),
            decode_steps_before=self.steps,
            start_ns=time.monotonic_ns(),
        )
        return True

    def finish(self):
        """Called after any PCP shard and immediately before the pending local decode."""
        resume = time.monotonic_ns()
        require(self.record is not None and "resume_ns" not in self.record, "Missing or repeated G5.40 helper handoff")
        self.record["resume_ns"] = resume
        save(self.path, self.record)


def verify_probe(folder, trial, device, streams):
    """All clients and workers use time.monotonic_ns on this one host."""
    row = json.loads((folder / f"g540-{device}.json").read_text())
    load = trial["helper_load"]
    requests = row["requests"]
    ids = [r["request"] for r in requests]
    cached = row["cached_ids"]
    scheduled = row["scheduled"]
    steps = row["decode_steps_before"]
    start, resume = row["start_ns"], row["resume_ns"]
    require(
        row["device"] == device
        and all(row[k] == trial[k] for k in ("index", "mode", "seed"))
        and len(ids) == len(set(ids)) == len(cached) == len(streams) == load > 0
        and all(isinstance(r, str) and r for r in ids)
        and set(cached) == set(scheduled) == set(ids)
        and all(type(n) is int and n == 1 for n in scheduled.values())
        and all(type(n) is int and n > 0 for n in (steps, start, resume))
        and start <= resume,
        f"Wrong G5.40 helper decode on D{device}",
    )
    for i, stream in enumerate(sorted(streams, key=lambda r: r["index"])):
        require(
            stream["device"] == device
            and stream["index"] == i
            and _identity(ids[i], stream)
            and stream["prompt_sha256"]
            == requests[i]["prompt_sha256"]
            == digest(helper_prompt(trial["seed"], device, i))
            and stream["first_ns"] <= start <= resume <= stream["last_ns"],
            f"Unmatched G5.40 helper stream D{device}/{i}",
        )
    return dict(
        device=device, decode_steps_before=steps, start_ns=start, resume_ns=resume, pause_ms=(resume - start) / 1e6
    )
