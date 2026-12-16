# SPDX-License-Identifier: Apache-2.0
"""Bundle a G2 or G2.1 launcher and worker from the same committed revision for an offline host."""

from __future__ import annotations

import argparse
import io
import subprocess
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parents[3]
EXPERIMENT = "examples/disaggregated_prefill_v1/pcp_live_g1"
ENGINE = "vllm_ascend/worker/append_pcp"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--g21", action="store_true", help="Bundle the G2.1 five-arm experiment as pcp-g21.zip")
    parser.add_argument("--out", type=Path, help="New zip path")
    args = parser.parse_args()
    version = "g21" if args.g21 else "g2"
    base_name = f"pcp-{version}"
    dest = args.out or Path(f"{base_name}.zip")
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    data = subprocess.check_output(["git", "archive", "--format=zip", revision, "--", EXPERIMENT, ENGINE], cwd=ROOT)
    with ZipFile(io.BytesIO(data)) as source:
        for required in (f"{EXPERIMENT}/run_{version}.sh", f"{ENGINE}/layout.py", f"{ENGINE}/execution.py"):
            source.getinfo(required)
        with ZipFile(dest, "x", compression=ZIP_DEFLATED) as archive:
            for item in source.infolist():
                if item.is_dir():
                    continue
                path = Path(item.filename)
                base = EXPERIMENT if item.filename.startswith(EXPERIMENT + "/") else "vllm_ascend/worker"
                contents = source.read(item)
                item.filename = base_name + "/" + path.relative_to(base).as_posix()
                archive.writestr(item, contents)
            archive.writestr(base_name + "/REVISION", revision + "\n")
    print(f"{revision}  {dest.resolve()}")


if __name__ == "__main__":
    main()
