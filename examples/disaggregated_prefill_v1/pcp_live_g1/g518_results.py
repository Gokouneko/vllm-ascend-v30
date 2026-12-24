# SPDX-License-Identifier: Apache-2.0
"""Compress a G5.18 or G5.20 summary and verify the exact bytes of both checksum entries locally."""

from __future__ import annotations

import argparse
import hashlib
import json
import lzma
from pathlib import Path

STATUSES = ("PASS", "CANDIDATE", "REVIEW", "FAIL")


def pack(root: Path, run: int = 1, *, stage="g518") -> tuple[Path, Path]:
    if stage not in ("g518", "g520"):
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


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="Experiment output directory containing summary.json")
    parser.add_argument("--g520", action="store_true", help="Require G5.20 instead of G5.18")
    parser.add_argument("--run", type=int, default=1, help="Positive run number for output names")
    args = parser.parse_args(argv)
    try:
        archive, manifest = pack(args.root, args.run, stage="g520" if args.g520 else "g518")
    except (OSError, ValueError, lzma.LZMAError) as exc:
        parser.error(str(exc))
    print(archive)
    print(manifest)


if __name__ == "__main__":
    main()
