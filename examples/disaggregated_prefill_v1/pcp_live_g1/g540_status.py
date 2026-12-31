# SPDX-License-Identifier: Apache-2.0
"""Read a G5.40 run without touching the workload or importing the model stack."""

import argparse
import json
import time
from collections import Counter
from pathlib import Path


def _read(path):
    return json.loads(path.read_bytes())


def _review(data):
    if data.get("status") not in ("G540_SMOKE_REVIEW", "G540_REVIEW"):
        raise ValueError("Expected a G5.40 run directory")
    missing, totals = [], Counter()
    for load, owner in data["by_background"].items():
        for n, helper in owner["by_helper_load"].items():
            for length, cell in helper["by_length"].items():
                reuse = cell["paired_scores"]["reuse"]
                totals.update(reuse)
                if not reuse["n"]:
                    missing.append(f"{load}/{n}/{length}")
    counts = " ".join(
        f"{key}={totals[key]}" for key in ("n", "excluded", "both_correct", "both_wrong", "lost", "gained")
    )
    note = " no_comparable_reuse=" + ",".join(missing) if missing else ""
    return f"{data['status']} trials={data['trials']} {_profile(data)} reuse_pairs {counts}{note}", 0


def status(root):
    """Return (message, exit code). A missing exit code means no terminal receipt yet."""
    graph = root / "graph"
    # The deployment publishes failures before the parent collects diagnostics.
    # Only the parent writes a completed review, after verifying the entire run.
    for folder in (graph, root):
        for name in ("failure.json", "summary.json"):
            path = folder / name
            if not path.is_file():
                continue
            result = _read(path)
            if name == "failure.json" or result.get("status", "").endswith("_FAIL"):
                # Exception text can include prompts. Print only the stage and identifiers.
                trial = result.get("current") or result.get("diagnostics", {}).get("current", {})
                return (
                    f"FAIL stage={result.get('stage')} error_type={result.get('error_type')} "
                    f"index={trial.get('index')} owner_load={trial.get('background')} "
                    f"per_helper={trial.get('helper_load')} tokens={trial.get('suffix')}",
                    1,
                )
            if folder == root:
                return _review(result)

    plan = _read(graph / "plan.json")
    if not plan.get("g540_load"):
        raise ValueError("Expected a G5.40 graph plan")
    cells = len(_owners(plan)) * len(plan["helper_loads"]) * len(plan["lengths"])
    total = cells * (8 if plan.get("g535_smoke") else 33) + 1
    marker = graph / "current.json"
    if not marker.is_file():
        return f"Awaiting first trial out of {total} {_profile(plan)}", None
    index = _read(marker)["index"]
    # G5.40 starts a trial only after verifying the previous one.
    folder = next(graph.glob(f"{index:03d}-d*-u*-*"), None)
    checked = index + int(folder is not None and (folder / "checked.json").is_file())
    phase = "awaiting review" if checked == total else "running"
    return f"checked={checked}/{total} latest_index={index} {phase} {_profile(plan)}", None


def _owners(data):
    return data.get("owner_loads", [4] if data.get("g535_smoke") or data.get("smoke") else [4, 16])


def _profile(data):
    reuse = "fixed" if data.get("fixed_reuse") else "conversation"
    if data.get("answer_reuse"):
        reuse = "answer"
    return (
        f"owner_loads={_owners(data)} streams_per_helper={data['helper_loads']} lengths={data['lengths']} reuse={reuse}"
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="G5.40 OUT directory containing graph/")
    parser.add_argument("--watch", action="store_true", help="Poll every 30 seconds until REVIEW or FAIL")
    args = parser.parse_args(argv)
    while True:
        try:
            message, code = status(args.root)
        except (OSError, ValueError, KeyError) as exc:
            parser.error(str(exc))
        print(message, flush=True)
        if code is not None or not args.watch:
            return code or 0
        time.sleep(30)


if __name__ == "__main__":
    raise SystemExit(main())
