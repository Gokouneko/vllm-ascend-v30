# SPDX-License-Identifier: Apache-2.0
"""Queue independent G5.40 follow-up controls and a busy-helper matrix on one set of devices."""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import time
from dataclasses import dataclass, replace
from pathlib import Path

import g540_followup
import g540_protocols
import g540_stats
import g540_status
from g1_verify import require
from g5_sweeps import CONTROL_SEED
from g540_evening import export_pair
from g540_plan import (
    CONFIRM_BASES,
    CONFIRM_LOADS,
    LONG_8_HELPERS,
    VALIDATION_BASE,
    VALIDATION_LENGTHS,
    VALIDATION_LOADS,
)

HERE = Path(__file__).resolve().parent
QUICK_BUDGET = 40 * 60
TEARDOWN_RESERVE = 5 * 60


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
    match_3h: bool = False
    reverse_arms: bool = False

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
            *(["--g540-match-3h"] if self.match_3h else []),
            *(["--g540-reverse-arms"] if self.reverse_arms else []),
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
CONFIRM5 = tuple(
    Stage(f"confirm5-{seed}", helpers=CONFIRM_LOADS, reuse="answer", seed_base=seed) for seed in CONFIRM_BASES
)
SMOKE32 = Stage("smoke32", (32,), (5,), reuse="answer", smoke=True)
# Reuse the previous 24/5 and 32/4 inputs. One deployment includes its own warmup and audits.
QUICK = Stage("quick32", (32,), (5,), reuse="answer")
QUICK_3072 = Stage("quick3072", (32,), (4, 5), (3072,), reuse="answer", match_3h=True)
# 8192 with 16 owner streams previously ran out of memory during HCCL setup.
# Keep the larger-memory comparison separate and opt-in, with no automatic retry.
QUICK_8192 = Stage("quick8192", (4,), (1, 2), (8192,), reuse="answer")
QUICK_8192_8 = Stage("quick8192-8", (8,), LONG_8_HELPERS, (8192,), reuse="answer")
QUICK_8192_32 = Stage("quick8192-32", (32,), (4, 5), (8192,), reuse="answer")
LONG_APPEND_STAGES = (QUICK_8192, QUICK_8192_8, QUICK_8192_32)
QUICK_MINUTES = {
    "quick": "17-20",
    "quick3072": "27-30",
    "quick8192": "28-33",
    "quick8192-8": "35-40",
    "quick8192-32": "28-33",
}
SWEEPS = tuple(Stage(f"lengths{owner}", (owner,), (2, 4, 5), (2048, 3072, 4096), reuse="answer") for owner in (32, 24))
# Reduce the grid, keeping every remaining comparison at six seeds and two paired repeats.
SHORT_SWEEPS = tuple(replace(stage, helpers=(2, 4)) for stage in SWEEPS)
SHORT_SMOKE32 = replace(SMOKE32, helpers=(max(SHORT_SWEEPS[0].helpers),))
VALIDATION = tuple(
    Stage(f"validate{owner}", (owner,), VALIDATION_LOADS, VALIDATION_LENGTHS, reuse="answer", seed_base=VALIDATION_BASE)
    for owner in (32, 24)
)
EVENING_REVERSED = tuple(
    replace(stage, name=f"reverse{stage.owners[0]}", reverse_arms=True) for stage in reversed(VALIDATION)
)
UNIFIED_BATCHES = {
    "quick": (QUICK,),
    "quick3072": (QUICK_3072,),
    **{stage.name: (stage,) for stage in LONG_APPEND_STAGES},
    "unified": (SMOKE32, *SWEEPS, *CONFIRM5),
    # The second holdout swaps ABBA and BAAB relative to the original 4096-token cases.
    "3h": (SHORT_SMOKE32, *SHORT_SWEEPS, CONFIRM5[1]),
    "validate": (SMOKE32, *VALIDATION),
    "evening": (SMOKE32, *VALIDATION, *EVENING_REVERSED),
}
BATCHES = {
    "controls": CONTROLS,
    "matrix": MATRIX,
    "all": CONTROLS + MATRIX,
    "boundary": BOUNDARY,
    "boundary5": (*BOUNDARY[:2], Stage("boundary5", helpers=(4, 5, 6, 8), reuse="answer")),
    "confirm5": CONFIRM5,
    **UNIFIED_BATCHES,
}


def _read(path):
    return json.loads(path.read_bytes())


def _owner_oom(root, stage, args, rc):
    """Only a confirmed local allocation failure on the 32-stream owner permits a smaller run."""
    if stage.owners != (32,) or rc != 1 or not (root / "failure.json").is_file():
        return False
    graph = root / "graph"
    top = _read(root / "summary.json")
    status = "G540_SMOKE_FAIL" if stage.smoke else "G540_FAIL"
    if top.get("status") != status or top.get("stage") != "graph" or top.get("completed") != []:
        return False
    if not (graph / "failure.json").is_file():
        return False
    failure = _read(graph / "summary.json")
    plan = _read(graph / "plan.json")
    devices = [int(d) for d in args.devices.split(",")]
    owner = devices[-1]
    error = top.get("error_type")
    workers = top.get("diagnostics", {}).get("workers", [])
    if not (
        error
        and error not in ("KeyboardInterrupt", "SystemExit")
        and failure.get("status") == status
        and failure.get("error_type") == error
        and failure.get("stage") in ("matrix", f"startup/d{owner}")
        and plan.get("g540_load")
        and plan.get("devices") == devices
        and plan.get("p_device") == args.p_device
        and plan.get("owner_loads") == [32]
        and top.get("memory", {}).get("owners") == [owner]
        and {w["device"] for w in workers} == {*devices, args.p_device}
        and [w["device"] for w in workers if w["oom"]] == [owner]
        and not any(w.get("hccl_oom") for w in workers)
    ):
        return False
    # The child already ran shutdown(). Probe its session groups without signalling or killing them.
    pids = _read(graph / "pids.json")
    require(
        {"prefiller", *(f"d{d}" for d in devices)} <= pids.keys()
        and all(type(pid) is int and pid > 1 for pid in pids.values()),
        "Missing service process groups after OOM",
    )
    for pid in pids.values():
        try:
            os.killpg(pid, 0)
        except ProcessLookupError:
            continue
        raise RuntimeError(f"Service group {pid} still present after OOM")
    export = root.parent / "return" / stage.name
    export.mkdir(parents=True)
    # The top-level summary has sanitized worker diagnostics. failure.json may contain request text.
    shutil.copyfile(root / "summary.json", export / "oom.json")
    return True


def _long_append_oom(root, stage, rc):
    # The 8192 queues stop on any worker OOM, including a collective reporting
    # the failure of a peer. This is diagnostic only, never a fallback signal.
    if rc != 1 or not (root / "failure.json").is_file() or not (root / "summary.json").is_file():
        return False
    summary = _read(root / "summary.json")
    if (
        summary.get("status") != "G540_FAIL"
        or summary.get("stage") != "graph"
        or not any(w.get("oom") for w in summary.get("diagnostics", {}).get("workers", []))
    ):
        return False
    export = root.parent / "return" / stage.name
    export.mkdir(parents=True)
    # The launcher publishes a sanitized summary separately from private failure logs.
    shutil.copyfile(root / "summary.json", export / "oom.json")
    return True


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
        and report.get("g540_match_3h", False) is stage.match_3h
        and report.get("g540_reverse_arms", False) is stage.reverse_arms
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
    if stage in (*SWEEPS, *SHORT_SWEEPS, QUICK, QUICK_3072, *LONG_APPEND_STAGES):
        table += "\n" + g540_stats.impact(report)
    if stage == QUICK_8192_8:
        table += "\n" + g540_stats.helper_impact(report) + "\n" + g540_stats.seed_impact(report)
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
    if stage in BOUNDARY[:2] or any(stage in stages for stages in UNIFIED_BATCHES.values()):
        # Preserve wrong-answer diagnostics even when this stops the queue.
        details = g540_followup.inspect(root)
        (export / "followup.json").write_text(json.dumps(details, indent=2) + "\n")
    if stage in (*BOUNDARY[:2], SMOKE32, SHORT_SMOKE32):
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


def _quick_launch(command, env, output, deadline):
    # The shell wrappers exec launch_g5. SIGTERM lets it shut down its independent
    # worker sessions in finally. subprocess.run(timeout=...) would kill it outright.
    require(time.monotonic() < deadline - TEARDOWN_RESERVE, "No time left for a short run")
    process = subprocess.Popen(command, env=env, stdout=output, stderr=subprocess.STDOUT)
    try:
        return process.wait(timeout=max(0, deadline - TEARDOWN_RESERVE - time.monotonic()))
    except subprocess.TimeoutExpired:
        print("G540_QUICK_TIMEOUT stopping launcher, reserving five minutes for cleanup", flush=True)
        process.terminate()
        try:
            process.wait(timeout=max(0, deadline - time.monotonic()))
        except subprocess.TimeoutExpired as exc:
            raise RuntimeError(
                f"Shutdown incomplete. Check launcher {process.pid} and {env['OUT']}/graph/pids.json"
            ) from exc
        path = Path(env["OUT"]) / "graph" / "pids.json"
        if path.is_file():
            for pid in _read(path).values():
                try:
                    os.killpg(pid, 0)
                except ProcessLookupError:
                    continue
                raise RuntimeError(f"Service group {pid} still present after timeout")
        return None


def run(args):
    quick = args.batch in QUICK_MINUTES
    # The standalone evening 8-stream run includes a third helper level (100 trials).
    budget = 50 * 60 if args.batch == QUICK_8192_8.name else QUICK_BUDGET
    deadline = time.monotonic() + budget if quick else None
    require(not quick or args.after is None, "The short run cannot wait for another test via --after")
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
    label = "quick" if quick else "night"
    print(f"G540 {label}: {sum(stage.trials for stage in stages)} trials, output={root}", flush=True)
    if args.batch == "evening":
        print("Evening validation: two timing orders, expected 4.5-5 hours.", flush=True)
    if quick:
        if args.batch == QUICK_8192_8.name:
            print(
                "Standalone evening run. Start after the 805-trial queue exits. No automatic wait or retry.", flush=True
            )
        if args.batch == "quick8192-32":
            print(
                "High memory only: 232 owner KV blocks. Do not use this profile on the previous 64 GiB host.",
                flush=True,
            )
        print(
            f"One deployment, expected {QUICK_MINUTES[args.batch]} min. "
            f"At {(budget - TEARDOWN_RESERVE) // 60} min stop testing for cleanup. Budget {budget // 60} min.",
            flush=True,
        )
    if args.after is not None:
        check_previous(args.after, args.devices, args.p_device)
        print(f"Preceding run: {args.after.resolve()}", flush=True)
    if not args.dry_run:
        root.mkdir(parents=True, exist_ok=False)
        if args.after is not None:
            wait_for_previous(args.after.resolve())
    unified = args.batch in UNIFIED_BATCHES
    oom = None
    overview = root / "return" / "impact.txt"
    for stage in stages:
        if oom and stage.owners == (32,):
            print(f"Skipping {stage.name} after {oom} owner OOM", flush=True)
            continue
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
            if quick:
                rc = _quick_launch(command, env, output, deadline)
                if rc is None:
                    (root / "timeout.json").write_text(json.dumps(dict(stage=stage.name, status="G540_QUICK_TIMEOUT")))
                    return 124
            else:
                rc = subprocess.run(command, env=env, stdout=output, stderr=subprocess.STDOUT).returncode
        if stage in LONG_APPEND_STAGES and _long_append_oom(folder, stage, rc):
            print("G540_QUICK_OOM no retry", root, flush=True)
            return 2
        if unified and _owner_oom(folder, stage, args, rc):
            if quick:
                print("G540_QUICK_OOM no retry", root, flush=True)
                return 2
            oom = stage.name
            message = f"PARTIAL: {oom} owner OOM. Skipping any remaining 32-stream stages."
            print(message, flush=True)
            with overview.open("a") as f:
                print(message, file=f)
            continue
        report = verify(folder, stage, rc)
        if unified and not stage.smoke:
            with overview.open("a") as f:
                print(f"\n{stage.name}   timing seeds {stage.seed_base + 1}..{stage.seed_base + 6}", file=f)
                print(g540_stats.impact(report), file=f)
            if stage.reverse_arms:
                first = _read(root / f"validate{stage.owners[0]}" / "summary.json")
                g540_stats.review(first)
                export_pair(first, report, overview.parent)
                del first
        if stage.name == "fixed":
            details = g540_followup.inspect(folder)
            (root / "return" / "followup.json").write_text(json.dumps(details, indent=2) + "\n")
        if stage.name == "conversation":
            comparison = g540_protocols.compare(_read(root / "fixed" / "summary.json"), report)
            (root / "return" / "protocols.json").write_text(json.dumps(comparison, indent=2) + "\n")
        del report
    if oom:
        print("G540_NIGHT_PARTIAL", root, flush=True)
        return 2
    print(f"G540_{label.upper()}_{'PREVIEW' if args.dry_run else 'REVIEW'}", root)
    return 0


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
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
