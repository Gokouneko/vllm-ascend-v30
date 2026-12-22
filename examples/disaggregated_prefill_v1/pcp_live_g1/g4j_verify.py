# SPDX-License-Identifier: Apache-2.0
"""Replay G4J scheduler, client and device evidence and export only aggregate and paired timing data."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import g4f_verify
import g4j_metrics
import g4j_plan
from g1_verify import digest, require
from g2_audit import validate_rows
from g2_verify import INVALID, LOCAL, WARM, _counts, _device, _identity, _read, _traffic, mixed_traffic
from g21_verify import _trace
from g22_plan import cache_salt, trial_dir
from g22_verify import _check_plan, _finish


def _admissions(folder, turns, size):
    # PR #19884 reports admission only. The second part of a split append is a cached continuation.
    shadow = _read(folder / "shadow.json")
    require(len(shadow) == 2, "Expected exactly one append and one reuse admission")
    by_id = {obs["request_id"]: obs for obs in shadow}
    partial = size < g4j_plan.SUFFIX
    steps = []
    for name, hit, scheduled, peers, helper, reason in (
        (
            "append",
            8192,
            size,
            len(turns["bg"]),
            0 if partial else size // 2,
            "partial_or_padded" if partial else "candidate",
        ),
        ("reuse", 12288, 128, 0, 0, "short"),
    ):
        row = turns[name]
        obs = by_id[row["request_id"]]
        expected = dict(
            round=row["round"],
            local_hit=hit,
            start=hit,
            scheduled=scheduled,
            prompt=row["prompt_tokens"],
            block=128,
            generating_peers=peers,
            would_owner=scheduled - helper,
            would_helper=helper,
            reason=reason,
        )
        require(all(obs[k] == v for k, v in expected.items()) and type(obs["step"]) is int, "Wrong admission")
        steps.append(obs["step"])
    return steps


class Audit(g4f_verify.Audit):
    """Apply the G4F execution checks per physical step and G4J comparisons per logical append."""

    def __init__(self, out, name, chunks, only):
        self.root = out / name / "C"
        self.config = cfg = _read(out / name / "config.json")
        self.plan = plan = _read(self.root / "g22.json")
        self.resident = resident = _read(self.root / "warm_helper.json")
        self.size = g4j_plan.SUFFIX // chunks
        require(
            cfg["experiment"] == "G4J"
            and cfg["seed"] == g4j_plan.SEED
            and cfg["bg_output"] == 128
            and cfg["chunks"] == plan["chunks"] == chunks
            and cfg["deployment"] == name
            and cfg["only"] == only
            and cfg["long_prefill_token_threshold"] == (self.size if chunks == 2 else 0)
            and not (out / name / "failure.json").exists()
            and not (self.root / "skipped.json").exists(),
            "Invalid or aborted deployment",
        )
        self.sequence = g4j_plan.trials(plan)
        _check_plan(cfg, plan, resident, rehearsal_half=self.size // 2)
        _traffic(resident, (WARM[0], WARM[2], WARM[1]), "warm_ms")
        prefix = resident["prefix_sha256"]
        require(
            resident["helper_model"] is True and len(prefix) == 64 and bytes.fromhex(prefix).hex() == prefix,
            "Invalid helper or prefix",
        )
        self.observed, self.arms, self.records = [], [], []
        self.sessions = set()
        self.end_step = self.end_ns = -1

    def _helper(self, folder, worker, trial, common):
        path = folder / "helper.json"
        if trial["mode"] == "B1":
            require(not path.exists() and "broadcasts" not in worker, "Unexpected native helper traffic")
            return None
        h = _read(path)
        require(
            all(h[k] == v for k, v in common.items())
            and h.get("layout") is None
            and h["helper_model"] is True
            and h["visible"] != worker["visible"]
            and h["pid"] != worker["pid"]
            and h["token_sha256"] == worker["suffix_ids_sha256"],
            "Wrong H participant, step or upper half",
        )
        _device(self.resident, h, self.config["model"], self.config["helper_device"])
        calls, tx, rx = mixed_traffic(self.size)
        _traffic(h, (calls, rx, tx), "forward_ms")
        _counts(h, self.size // 2)
        _trace(worker)
        _trace(h)
        self.receipt(h, "H", trial)
        return h

    def _step(self, trial, j, turns, warm, request, max_token):
        folder = g4j_plan.chunk_dir(self.root, trial, j)
        worker, entry = _read(folder / "worker.json"), _read(folder / "entry.json")
        cfg, size, n = self.config, self.size, trial["background"]
        split = trial["mode"] == "C"
        append = turns["append"]
        prefix = 8192 + j * size
        common = dict(
            trial_index=trial["index"],
            chunks=trial["chunks"],
            chunk_index=j,
            chunk_prefix=prefix,
            chunk_size=size,
            request=request,
            prompt_sha256=append["prompt_sha256"],
            prefix_sha256=warm["prefix_sha256"],
        )
        expected = dict(
            **common,
            g4j=True,
            g4f=True,
            accuracy_only=False,
            cell=trial["cell"],
            suffix=size,
            mode=trial["mode"],
            phase=trial["phase"],
            g4_candidate=trial["g4_candidate"],
            g4_label="OM" if split else "B1",
            g4f_arm=trial["g4f_arm"],
            append_arm=trial["append_arm"],
            scheduled=n + size,
            suffix_ids_sha256=digest(append["prompt_ids"][prefix + size // 2 : prefix + size]),
            warm_pages_match=True,
        )
        for record in (entry, worker):
            _device(warm, record, cfg["model"], cfg["d_device"])
            require(
                record.get("layout") is None
                and all(type(record[k]) is type(v) and record[k] == v for k, v in expected.items()),
                "Wrong decoder entry or receipt",
            )
        require(
            all(entry[k] == worker[k] for k in ("peers", "decode_lengths", "decode_ids"))
            and entry.get("row_plan") == worker.get("row_plan")
            and not (folder / "accepted.json").exists()
            and len(worker["peers"]) == len(set(worker["peers"])) == n
            and request not in worker["peers"],
            "Inconsistent entry and committed step",
        )
        _traffic(worker, mixed_traffic(size) if split else LOCAL, "mixed_ms", "teardown_ms")
        _counts(worker, n + (size // 2 if split else size))
        require(
            worker["committed"] is True
            and worker["kv_checked"] is split
            and worker["reuse_hit"] == 12288
            and _identity(worker["reuse_request"], turns["reuse"])
            and worker["teardown_phase"] == "resident"
            and worker["teardown_ms"] == 0
            and type(worker["vocab_size"]) is int
            and worker["vocab_size"] > max_token,
            "Missing commit, full reuse or vocabulary evidence",
        )
        if self.arms:
            first = self.arms[0]["worker"]
            _device(first, worker, cfg["model"], cfg["d_device"])
            require(worker["vocab_size"] == first["vocab_size"], "Changed vocabulary")
        top = worker["top1"]
        # Only the last part samples the first append output. Earlier logits may include a discarded row.
        require(
            len(worker["decode_lengths"]) == len(worker["decode_ids"]) == n
            and len(top) in (n, n + 1)
            and all(type(t) is int for t in worker["decode_lengths"] + worker["decode_ids"] + top)
            and (j + 1 < trial["chunks"] or (len(top) == n + 1 and top[-1] == append["output_ids"][0])),
            "Invalid mixed sampler evidence",
        )
        step = dict(trial, suffix=size)
        helper = self._helper(folder, worker, step, common)
        # This checks the frozen geometry and all layer receipts, then binds inputs and samples by runner order.
        self._observe_execution(turns, worker, step)
        mixed = self.observed.pop()["mixed"]
        positions = [item["mixed_positions"][0] for item in mixed]
        # _observe_execution mapped the actual runner rows back to client stream order.
        slots = [item["slots"][0] for item in mixed]
        self.arms.append(dict(warm=warm, worker=worker, helper=helper))
        return dict(mixed_ms=worker["mixed_ms"], positions=positions, slots=slots)

    def add(self, trial):
        folder = trial_dir(self.root, trial)
        cfg = dict(self.config, background=trial["background"], g4c_stream=trial["g4c_stream"])
        rows = [json.loads(line) for line in (folder / "requests.jsonl").read_text().splitlines() if line.strip()]
        turns = validate_rows(rows, cfg, trial["mode"], suffix=trial["suffix"])
        index, chunks = trial["index"], trial["chunks"]
        salt = cache_salt(self.plan["nonce"], index)
        session = turns["prime"]["session"]
        start_step, end_step = _admissions(folder, turns, self.size)
        require(
            all(row["cache_salt"] == salt for row in rows)
            and session not in self.sessions
            and turns["prime"]["send_ns"] >= self.end_ns
            and self.end_step < start_step < end_step
            and end_step >= start_step + chunks,
            "Bad cache salt, repeated session or overlapping trials",
        )
        self.sessions.add(session)
        self.end_ns, self.end_step = turns["reuse"]["done_ns"], end_step
        warm = _read(folder / "warm.json")
        _traffic(warm, WARM if not index else LOCAL, "warm_ms")
        require(
            warm["trial_index"] == index
            and warm["mode"] == trial["mode"]
            and _identity(warm["request"], turns["prime"])
            and warm["source_request"] == self.resident["request"]
            and (warm["request"] == self.resident["request"]) == (index == 0)
            and warm["prefix_sha256"] == self.resident["prefix_sha256"]
            and not (folder / "warm_helper.json").exists(),
            "Wrong resident prefix",
        )
        marker = _read(folder / "worker.json")
        request = marker["request"]
        helper_path = folder / "helper.json"
        require(
            marker == dict(trial_index=index, chunks=chunks, request=request)
            and _identity(request, turns["append"])
            and (_read(helper_path) == marker if trial["mode"] == "C" else not helper_path.exists())
            and set(folder.glob("chunk-*")) == {g4j_plan.chunk_dir(self.root, trial, j) for j in range(chunks)},
            "Unexpected completion markers or chunk set",
        )
        max_token = max(max(r["prompt_ids"] + r["output_ids"]) for r in rows)
        steps = []
        earliest = turns["append"]["send_ns"]
        for j in range(chunks):
            step = self._step(trial, j, turns, warm, request, max_token)
            worker = self.arms[-1]["worker"]
            start = worker["mixed_start_ns"]
            require(type(start) is int and start >= earliest and step["mixed_ms"] > 0, "Overlapping mixed forwards")
            earliest = start + round(step["mixed_ms"] * 1e6)
            require(earliest <= turns["append"]["first_ns"], "Forward outside append TTFT")
            if j:
                previous = self.arms[-2]["worker"]
                require(
                    set(worker["peers"]) == set(previous["peers"])
                    and worker["reuse_request"] == previous["reuse_request"]
                    and step["positions"] == [p + 1 for p in steps[-1]["positions"]],
                    "Discontinuous mixed steps",
                )
            steps.append(step)
        self.records.append(dict(trial=trial, turns=turns, steps=steps))

    def finish(self):
        link = _finish(self.root, self.config, self.arms, self.records[-1]["turns"], self.resident, step_size=self.size)
        return dict(
            trials=len(self.records),
            timed_trials=sum(t["phase"] == "timing" for t in self.sequence),
            steps=len(self.arms),
            step_size=self.size,
            splits=link["splits"],
            calls=link["calls"],
            prefix_transfers=link["prefix_transfers"],
        )


def verify(out: Path):
    stage, counts, data = "deployments", {}, {}
    try:
        deployments = g4j_metrics.DEPLOYMENTS
        found = [name for name in deployments if (out / name).exists()]
        require(found, "No G4J deployment")
        only = "both" if len(found) == 2 else found[0]
        reference = None
        for name in found:
            stage = f"{name}/config"
            audit = Audit(out, name, deployments[name], only)
            identity = tuple(audit.config[k] for k in ("model", "d_device", "helper_device"))
            require(reference is None or identity == reference, "Changed model or deployment devices")
            reference = identity
            for trial in audit.sequence:
                stage = f"{name}/trial-{trial['index']}"
                audit.add(trial)
            stage = f"{name}/lifetime"
            counts[name] = audit.finish()
            data[name] = audit.records
        stage = "metrics"
        metrics = g4j_metrics.summarize(data)
        return dict(status="G4J_REVIEW" if metrics["review"] else "G4J_PASS", deployments=counts, **metrics)
    except INVALID as exc:
        # Exceptions may contain model paths, client IDs or raw data. Report the location in the fixed plan only.
        return dict(status="G4J_FAIL", stage=stage, error_type=type(exc).__name__, deployments=counts)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    result = verify(parser.parse_args().run_dir)
    print(json.dumps(result, allow_nan=False, separators=(",", ":")))
    raise SystemExit(0 if result["status"] == "G4J_PASS" else 1)
