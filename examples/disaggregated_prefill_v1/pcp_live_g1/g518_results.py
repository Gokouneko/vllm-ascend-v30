# SPDX-License-Identifier: Apache-2.0
"""Compress a G5 summary and verify both the raw and the archived bytes locally."""

from __future__ import annotations

import argparse
import hashlib
import json
import lzma
from pathlib import Path

STATUSES = ("PASS", "CANDIDATE", "REVIEW", "FAIL")
SPLIT_STAGES = (
    "g521",
    "g523",
    "g524",
    "g525",
    "g526",
    "g527",
    "g529",
    "g530",
    "g531",
    "g532",
    "g534",
    "g535",
    "g535_smoke",
    "g536",
    "g536_smoke",
    "g537",
    "g537_smoke",
    "g538",
    "g538_smoke",
    "g539",
    "g539_smoke",
    "g540",
    "g540_smoke",
    "g541",
    "g541_smoke",
)


def pack(root: Path, run: int = 1, *, stage="g518") -> tuple[Path, Path]:
    if stage not in ("g518", "g520", *SPLIT_STAGES):
        raise ValueError("Unknown experiment")
    label = stage.upper()
    if type(run) is not int or run < 1:
        raise ValueError("--run must be a positive integer")
    raw = (root / "summary.json").read_bytes()
    summary = json.loads(raw)
    if not isinstance(summary, dict) or summary.get("status") not in {f"{label}_{s}" for s in STATUSES}:
        raise ValueError(f"Expected a {label} summary.json")

    name = f"pcp-live-{stage}-run{run}-summary.json"
    archive = root / f"{name}.xz"
    manifest = root / f"{name}.sha256"
    compressed = lzma.compress(raw, format=lzma.FORMAT_XZ)
    if archive.exists() and archive.read_bytes() != compressed:
        raise FileExistsError(f"Different archive already exists at {archive}. Choose a new --run.")
    if not archive.exists():
        if manifest.exists():
            raise FileExistsError(f"Checksum file already exists at {manifest}. Choose a new --run.")
        with archive.open("xb") as output:
            output.write(compressed)

    # Hash the published archive itself. Recompressing the JSON can change the XZ stream.
    stored = archive.read_bytes()
    if lzma.decompress(stored, format=lzma.FORMAT_XZ) != raw:
        raise ValueError(f"{label} archive does not reproduce summary.json")
    checksums = (
        f"{hashlib.sha256(raw).hexdigest()}  {name}\n{hashlib.sha256(stored).hexdigest()}  {archive.name}\n"
    ).encode("ascii")
    if manifest.exists():
        if manifest.read_bytes() != checksums:
            raise FileExistsError(f"Different checksums already exist at {manifest}. Choose a new --run.")
    else:
        with manifest.open("xb") as output:
            output.write(checksums)
    return archive, manifest


def result_files(root: Path, run: int = 1, *, stage="g518") -> tuple[Path, ...]:
    """Keep the complete archive locally. Return only the files needed to reconstruct it."""
    archive, manifest = pack(root, run, stage=stage)
    limit = 75_000
    if stage not in SPLIT_STAGES or archive.stat().st_size <= limit:
        return archive, manifest
    data = archive.read_bytes()
    parts = []
    for i, offset in enumerate(range(0, len(data), limit), 1):
        path = archive.with_name(f"{archive.name}.part{i:02d}")
        chunk = data[offset : offset + limit]
        if not path.exists():
            with path.open("xb") as output:
                output.write(chunk)
        if path.read_bytes() != chunk:
            raise FileExistsError(f"Different part at {path}. Choose a new --run.")
        parts.append(path)
    return (*parts, manifest)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="Experiment output directory containing summary.json")
    stage = parser.add_mutually_exclusive_group()
    stage.add_argument("--g520", action="store_const", dest="stage", const="g520", help="Require G5.20")
    stage.add_argument("--g521", action="store_const", dest="stage", const="g521", help="Require G5.21")
    stage.add_argument("--g523", action="store_const", dest="stage", const="g523", help="Require G5.23")
    stage.add_argument("--g524", action="store_const", dest="stage", const="g524", help="Require G5.24")
    stage.add_argument("--g525", action="store_const", dest="stage", const="g525", help="Require G5.25")
    stage.add_argument("--g526", action="store_const", dest="stage", const="g526", help="Require G5.26")
    stage.add_argument("--g527", action="store_const", dest="stage", const="g527", help="Require G5.27")
    stage.add_argument("--g529", action="store_const", dest="stage", const="g529", help="Require G5.29")
    stage.add_argument("--g530", action="store_const", dest="stage", const="g530", help="Require G5.30")
    stage.add_argument("--g535", action="store_const", dest="stage", const="g535", help="Require G5.35")
    stage.add_argument("--g536", action="store_const", dest="stage", const="g536", help="Require G5.36")
    stage.add_argument("--g537", action="store_const", dest="stage", const="g537")
    stage.add_argument("--g537-smoke", action="store_const", dest="stage", const="g537_smoke")
    stage.add_argument("--g539", action="store_const", dest="stage", const="g539")
    stage.add_argument("--g539-smoke", action="store_const", dest="stage", const="g539_smoke")
    stage.add_argument("--g540", action="store_const", dest="stage", const="g540")
    stage.add_argument("--g540-smoke", action="store_const", dest="stage", const="g540_smoke")
    stage.add_argument("--g541", action="store_const", dest="stage", const="g541")
    stage.add_argument("--g541-smoke", action="store_const", dest="stage", const="g541_smoke")
    stage.add_argument("--g538", action="store_const", dest="stage", const="g538")
    stage.add_argument("--g538-smoke", action="store_const", dest="stage", const="g538_smoke")
    stage.add_argument(
        "--g536-smoke", action="store_const", dest="stage", const="g536_smoke", help="Require G5.36 smoke"
    )
    stage.add_argument(
        "--g535-smoke", action="store_const", dest="stage", const="g535_smoke", help="Require G5.35 smoke"
    )
    stage.add_argument("--g534", action="store_const", dest="stage", const="g534", help="Require G5.34")
    stage.add_argument("--g532", action="store_const", dest="stage", const="g532", help="Require G5.32")
    stage.add_argument("--g531", action="store_const", dest="stage", const="g531", help="Require G5.31")
    parser.add_argument("--run", type=int, default=1, help="Positive run number for output names")
    args = parser.parse_args(argv)
    try:
        paths = result_files(args.root, args.run, stage=args.stage or "g518")
    except (OSError, ValueError, lzma.LZMAError) as exc:
        parser.error(str(exc))
    for path in paths:
        print(path)


if __name__ == "__main__":
    main()
