# SPDX-License-Identifier: Apache-2.0
"""Queue independent G5.40 follow-up controls and a busy-helper matrix on one set of devices."""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path

import g540_followup
import g540_protocols
import g540_stats
import g540_status
from g1_verify import require
from g5_sweeps import CONTROL_SEED
from g540_plan import CONFIRM_BASES, CONFIRM_LOADS

HERE = Path(__file__).resolve().parent


def _csv(values):
    return ",".join(map(str, values))


@dataclass(frozen=True)
class Stage:
    name: str
    owners: tuple = (24,)
    helpers: tuple = (4,)
    lengths: tuple = (4096,)
    reuse: str = "fixed"
    smoke: bool = False
    seed_base: int = CONTROL_SEED

    @property
    def trials(self):
        return len(self.owners) * len(self.helpers) * len(self.lengths) * (8 if self.smoke else 33) + 1

    def command(self, site):
        return [
            "bash",
            str(HERE / "run_g540.sh"),
            *site,
            "--owner-loads",
            _csv(self.owners),
            "--helper-loads",
            _csv(self.helpers),
            "--lengths",
            _csv(self.lengths),
            *(["--seed", str(self.seed_base)] if self.seed_base != CONTROL_SEED else []),
            *([] if self.reuse == "conversation" else [f"--{self.reuse}-reuse"]),
            *(["--smoke"] if self.smoke else []),
        ]


CONTROLS = (Stage("fixed"), Stage("conversation", reuse="conversation"))
MATRIX = (
    Stage("peak", (8, 16, 24), (16,), smoke=True),
    Stage("matrix", (8, 16, 24), (2, 4, 16), (2048, 4096)),
)
BOUNDARY = (
    Stage("answer-smoke", reuse="answer", smoke=True),
    Stage("answer-check", reuse="answer"),
    Stage("boundary", helpers=(4, 6, 8), reuse="answer"),
)
BATCHES = {
    "controls": CONTROLS,
    "matrix": MATRIX,
    "all": CONTROLS + MATRIX,
    "boundary": BOUNDARY,
    "boundary5": (*BOUNDARY[:2], Stage("boundary5", helpers=(4, 5, 6, 8), reuse="answer")),
    "confirm5": tuple(
        Stage(f"confirm5-{seed}", helpers=CONFIRM_LOADS, reuse="answer", seed_base=seed) for seed in CONFIRM_BASES
    ),
}


def _read(path):
    return json.loads(path.read_bytes())


def _check_archive(root, smoke):
    stem = "pcp-live-g540" + ("_smoke" if smoke else "") + "-run1-summary.json"
    path = root / (stem + ".xz")
    manifest = root / (stem + ".sha256")
    archive = path.read_bytes()
    raw = (root / "summary.json").read_bytes()
    expected = f"{hashlib.sha256(raw).hexdigest()}  {stem}\n{hashlib.sha256(archive).hexdigest()}  {stem}.xz\n"
    require(manifest.read_text() == expected, f"Bad checksums in {root}")
    parts = sorted(root.glob(stem + ".xz.part*"), key=lambda p: int(p.suffix[5:]))
    if len(archive) > 75_000 or parts:
        require(
            [p.name for p in parts] == [f"{stem}.xz.part{i:02d}" for i in range(1, len(parts) + 1)]
            and b"".join(p.read_bytes() for p in parts) == archive,
            f"Missing or inconsistent parts in {root}",
        )
    return [manifest, *(parts or [path])]


def check_previous(root, devices, prefiller):
    plan = _read(root / "graph" / "plan.json")
    require(
        plan.get("g540_load")
        and not plan.get("g535_smoke")
        and len(plan["owner_loads"]) * len(plan["helper_loads"]) * len(plan["lengths"]) == 27
        and _csv(plan["devices"]) == devices
        and plan["p_device"] == prefiller,
        "--after must point to the current full G5.40 run on these same devices",
    )


def wait_for_previous(root):
    """The G5.40 launcher tears down workers before publishing its top-level report."""
    while True:
        message, code = g540_status.status(root)
        print(f"Waiting for {root}: {message}", flush=True)
        if code is not None:
            require(code == 0, "Preceding run failed")
            break
        time.sleep(30)
    require(_read(root / "summary.json")["trials"] == 892, "Expected the preceding 892-trial matrix")
    # The manifest precedes the parts. Do not start on a partial or failed export.
    for attempt in range(21):
        try:
            _check_archive(root, False)
            return
        except (FileNotFoundError, ValueError):
            if attempt == 20:
                raise
            time.sleep(15)


def verify(root, stage, rc):
    # g536_run.compare returns 1 on REVIEW. An exception may also return 1.
    require(
        rc == 1 and not any((d / "failure.json").exists() for d in (root, root / "graph")),
        f"Launcher failed or returned unexpectedly ({rc}) in {root}",
    )
    report = _read(root / "summary.json")
    require(
        report["status"] == ("G540_SMOKE_REVIEW" if stage.smoke else "G540_REVIEW")
        and report["trials"] == stage.trials
        and report.get("seed_base", CONTROL_SEED) == stage.seed_base
        and report["smoke"] is stage.smoke
        and report.get("fixed_reuse", False) is (stage.reuse == "fixed")
        and report.get("answer_reuse", False) is (stage.reuse == "answer")
        and report["owner_loads"] == list(stage.owners)
        and report["helper_loads"] == list(stage.helpers)
        and report["lengths"] == list(stage.lengths),
        f"Wrong run profile in {root}",
    )
    files = _check_archive(root, stage.smoke)
    table = g540_stats.review(report)
    (root / "review.txt").write_text(table + "\n")
    if stage.smoke and stage.reuse == "fixed":
        # A wrong follow-up is a diagnostic result. A missing comparison or failed initial retrieval is different.
        for owner in report["by_background"].values():
            cell = owner["by_helper_load"]["16"]["by_length"]["4096"]
            scores = cell["paired_scores"]
            require(
                scores["append"]["both_correct"] == 2
                and scores["reuse"]["n"] == 2
                and cell["net_saved_stream_ms_per_token"]["n"] == 1,
                "Incomplete peak smoke or incorrect initial retrieval. Check peak/review.txt",
            )
    # Keep only the verified export files and the human-readable table, never raw request logs.
    export = root.parent / "return" / stage.name
    export.mkdir(parents=True)
    for path in [*files, root / "review.txt"]:
        shutil.copyfile(path, export / path.name)
    print(g540_status.status(root)[0], flush=True)
    if stage in BOUNDARY[:2] or stage.seed_base in CONFIRM_BASES:
        # Preserve wrong-answer diagnostics even when this stops the queue.
        details = g540_followup.inspect(root)
        (export / "followup.json").write_text(json.dumps(details, indent=2) + "\n")
    if stage in BOUNDARY[:2]:
        seeds = 1 if stage.smoke else 6
        block = report["by_background"][str(stage.owners[0])]["by_helper_load"][str(stage.helpers[0])]
        cell = block["by_length"][str(stage.lengths[0])]
        scores = cell["paired_scores"]
        require(
            cell["net_saved_stream_ms_per_token"]["n"] == seeds
            and all(
                scores[turn]["n"] == scores[turn]["both_correct"] == 2 * seeds and scores[turn]["excluded"] == 0
                for turn in ("append", "reuse")
            ),
            f"Incomplete or incorrect answer calibration. Check {export}",
        )
    return report


def run(args):
    stages = BATCHES[args.batch]
    site = [
        "--devices",
        args.devices,
        "--p-device",
        str(args.p_device),
        "--port",
        str(args.port),
        "--kv-port",
        str(args.kv_port),
        "--link-port",
        str(args.link_port),
    ]
    root = args.out.resolve()
    print(f"G540 night: {sum(stage.trials for stage in stages)} trials, output={root}", flush=True)
    if args.after is not None:
        check_previous(args.after, args.devices, args.p_device)
        print(f"Preceding run: {args.after.resolve()}", flush=True)
    if not args.dry_run:
        root.mkdir(parents=True, exist_ok=False)
        if args.after is not None:
            wait_for_previous(args.after.resolve())
    for stage in stages:
        folder = root / stage.name
        command = stage.command(site)
        env = dict(os.environ, OUT=str(folder), PYTHONUNBUFFERED="1")
        print(f"{stage.name} ({stage.trials}): {' '.join(command)}", flush=True)
        if args.dry_run:
            preview = subprocess.run([*command, "--dry-run"], env=env, check=True, text=True, stdout=subprocess.PIPE)
            require(f"total_trials={stage.trials} " in preview.stdout, "Unexpected trial count")
            for line in preview.stdout.splitlines():
                if line.startswith(("G540", "Low memory:", "Peak background streams:", "Owner:")):
                    print(line)
            continue
        log = root / (stage.name + ".log")
        with log.open("x") as output:
            rc = subprocess.run(command, env=env, stdout=output, stderr=subprocess.STDOUT).returncode
        report = verify(folder, stage, rc)
        if stage.name == "fixed":
            details = g540_followup.inspect(folder)
            (root / "return" / "followup.json").write_text(json.dumps(details, indent=2) + "\n")
        if stage.name == "conversation":
            comparison = g540_protocols.compare(_read(root / "fixed" / "summary.json"), report)
            (root / "return" / "protocols.json").write_text(json.dumps(comparison, indent=2) + "\n")
        del report
    print("G540_NIGHT_PREVIEW" if args.dry_run else "G540_NIGHT_REVIEW", root)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("/workspace/m0/pcp-results") / time.strftime("g540-night-%Y%m%d-%H%M%S"),
        help="New directory, independent of the current OUT",
    )
    parser.add_argument("--after", type=Path, help="Wait for the existing 892-trial G5.40 OUT directory")
    parser.add_argument("--batch", choices=BATCHES, default="all")
    parser.add_argument("--devices", default="6,7,10,11")
    parser.add_argument("--p-device", type=int, default=14)
    parser.add_argument("--port", type=int, default=19100)
    parser.add_argument("--kv-port", type=int, default=37000)
    parser.add_argument("--link-port", type=int, default=31587)
    parser.add_argument("--dry-run", action="store_true", help="Preview each deployment without waiting or writing")
    args = parser.parse_args()
    if not os.getenv("MODEL"):
        parser.error("Set MODEL to the Qwen3-30B-A3B BF16 directory")
    run(args)


if __name__ == "__main__":
    main()
