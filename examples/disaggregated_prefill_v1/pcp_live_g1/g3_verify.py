# SPDX-License-Identifier: Apache-2.0
"""Audit the resident length/concurrency sweep and compare only matching requests within each load."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import median

from g1_verify import require
from g2_audit import compare_rows
from g2_verify import INVALID, _device, _read
from g3_metrics import step_timing, summarize_cell, timing_pairs
from g3_plan import MAX_OUTPUT, MIN_OUTPUT, suite_trials
from g22_verify import _check_plan, _finish, _read_trial


class Audit:
    """Check each completed trial once during the run. Replay from the files once the link closes."""

    version = "G3"
    arms_per_group = 2

    def __init__(self, out: Path):
        self.root = out / "C"
        self.config = _read(out / "config.json")
        self.plan = _read(self.root / "g22.json")
        require(
            self.plan["g3"] is True and MIN_OUTPUT <= self.config["bg_output"] <= MAX_OUTPUT, "Expected the G3 sweep"
        )
        for version in (
            "g31",
            "g32",
            "g33",
            "g34",
            "g4",
            "g4r",
            "g4a",
            "g4b",
            "g4c",
            "g4d",
            "g4e",
            "g4f",
            "g4g",
            "g4h",
            "g4i",
        ):
            require(self.plan.get(version, False) is (self.version == version.upper()), f"Wrong {version} experiment")
        self.sequence = suite_trials(self.plan)
        self.per_cell = self.arms_per_group * (self.plan["pairs"] + 1)
        self.arms = []
        self.sessions = set()
        self.cells = []
        self.records = []
        self.changes = []
        self.resident = self.last = None

    def add(self, trial):
        index = len(self.arms)
        require(index < len(self.sequence) and self.sequence[index] == trial, "Wrong trial order or shape")
        if not index:
            self.resident = _read(self.root / "warm_helper.json")
            _check_plan(self.config, self.plan, self.resident, rehearsal_half=trial["suffix"] // 2)
        config = dict(self.config, background=trial["background"])
        if "g4c_stream" in trial:
            config["g4c_stream"] = trial["g4c_stream"]
        turns, arm, summary = _read_trial(self.root, trial, config, self.plan, self.resident)
        worker = arm["worker"]
        require(
            worker["cell"] == trial["cell"] and worker["suffix"] == trial["suffix"],
            "Worker executed a different G3 cell",
        )
        session = turns["prime"]["session"]
        require(session not in self.sessions, "Repeated session")
        if index:
            require(
                turns["prime"]["send_ns"] >= self.last["reuse"]["done_ns"]
                and summary["step"] > self.arms[-1]["shadow"][1]["step"],
                "Overlapping clients or non-increasing scheduler step",
            )
            first = self.arms[0]["worker"]
            _device(first, worker, config["model"], config["d_device"])
            require(first["vocab_size"] == worker["vocab_size"], "Vocabulary changed")
        if not self.records:
            self.reference = turns
        else:
            for diff in compare_rows(self.reference, turns)["mismatches"]:
                self.changes.append(
                    dict(
                        trial=index,
                        turn=diff["turn"],
                        stream=diff["index"],
                        field=diff["field"],
                        position=diff["position"],
                    )
                )
        self._observe(turns, worker, summary)
        self.sessions.add(session)
        self.last = turns
        self.arms.append(arm)
        self.records.append(summary)
        if len(self.records) == self.per_cell:
            self._complete_cell()

    def _observe(self, turns, worker, summary):
        if summary["pair"]:
            summary["timing"] = step_timing(turns["bg"], worker)

    def _complete_cell(self):
        first = self.records[0]
        cell = {k: first[k] for k in ("cell", "suffix", "background")}
        cell.update(first_trial=first["index"], last_trial=self.records[-1]["index"])
        # Keep the actual injection spread and the checked physical batch sizes in the compact report.
        before = [n for t in self.records[2:] for n in t["tokens_before_send"]]
        cell["tokens_before_send_range"] = [min(before), max(before)]
        cell["reuse_hit"] = first["reuse_hit"]
        cell["rows_per_layer"] = {
            t.get("layout", t["mode"]): dict(d=t["d_rows"], h=t["h_rows"]) for t in self.records[2:4]
        }
        if self.changes:
            # Avoid comparing performance after an input or greedy trajectory diverges.
            cell.update(status="REVIEW", mismatches=self.changes)
        else:
            self._summarize(cell)
            cell["status"] = (
                "OK"
                if all(row["valid_pairs"] == cell["pair_count"] for row in cell["summary"].values())
                else "INCOMPLETE"
            )
        self.cells.append(cell)
        self.records, self.changes = [], []

    def _summarize(self, cell):
        cell.update(summarize_cell(self.records))
        cell["step_timing"] = timing_pairs(self.records)
        split = [t for t in self.records[2:] if t["mode"] == "C"]
        cell["split_medians"] = {
            key: median(t["metrics"][key] for t in split) for key in ("d_exchange_ms", "h_forward_ms", "h_exchange_ms")
        }

    def report(self):
        return dict(
            status=f"{self.version}_PARTIAL",
            errors={},
            trials_completed=len(self.arms),
            lengths=self.plan["lengths"],
            backgrounds=self.plan["backgrounds"],
            pairs_per_cell=self.plan["pairs"],
            bg_output=self.config["bg_output"],
            cells=list(self.cells),
        )

    def finish(self):
        require(len(self.arms) == len(self.sequence) and not self.records, "Incomplete experiment")
        result = self.report()
        result["link"] = _finish(self.root, self.config, self.arms, self.last, self.resident)
        status = "PASS" if all(c["status"] == "OK" for c in self.cells) else "REVIEW"
        result["status"] = f"{self.version}_{status}"
        return result


def verify(out: Path, *, audit_type=Audit):
    audit = None
    stage = "config"
    try:
        audit = audit_type(out)
        for trial in audit.sequence:
            stage = f"trial-{trial['index']}"
            audit.add(trial)
        stage = "lifetime"
        return audit.finish()
    except INVALID as exc:
        result = audit.report() if audit else {}
        result.update(status=f"{audit_type.version}_FAIL", errors={stage: str(exc)})
        return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Rebuild the G3 report from a completed run without starting vLLM.")
    parser.add_argument("run_dir", type=Path, help="Original G3 output directory with config.json and C/")
    result = verify(parser.parse_args().run_dir)
    print(json.dumps(result, indent=2, allow_nan=False))
    raise SystemExit(0 if result["status"] == "G3_PASS" else 1)
