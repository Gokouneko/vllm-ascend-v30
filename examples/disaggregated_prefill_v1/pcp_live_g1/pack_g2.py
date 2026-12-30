# SPDX-License-Identifier: Apache-2.0
"""Bundle an experiment launcher and worker from the same committed revision for an offline host."""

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
    variants = parser.add_mutually_exclusive_group()
    variants.add_argument("--g537", action="store_const", const="g537", dest="version", help="Repeated PCP4 appends")
    variants.add_argument("--g539", action="store_const", const="g539", dest="version", help="PCP4 decoder chunks")
    variants.add_argument("--g540", action="store_const", const="g540", dest="version", help="PCP4 helper loads")
    variants.add_argument("--g541", action="store_const", const="g541", dest="version", help="Pure decode load curves")
    variants.add_argument("--g538", action="store_const", const="g538", dest="version", help="PCP4 append lengths")
    variants.add_argument("--g21", action="store_const", const="g21", dest="version", help="Bundle G2.1")
    variants.add_argument("--g22", action="store_const", const="g22", dest="version", help="Bundle G2.2")
    variants.add_argument("--g3", action="store_const", const="g3", dest="version", help="Bundle G3")
    variants.add_argument("--g31", action="store_const", const="g31", dest="version", help="Bundle G3.1")
    variants.add_argument("--g32", action="store_const", const="g32", dest="version", help="Bundle G3.2")
    variants.add_argument("--g33", action="store_const", const="g33", dest="version", help="Bundle G3.3")
    variants.add_argument("--g34", action="store_const", const="g34", dest="version", help="Bundle G3.4")
    variants.add_argument("--g4", action="store_const", const="g4", dest="version", help="Bundle G4")
    variants.add_argument("--g4r", action="store_const", const="g4r", dest="version", help="Bundle G4R")
    variants.add_argument("--g4a", action="store_const", const="g4a", dest="version", help="Bundle G4A")
    variants.add_argument("--g4b", action="store_const", const="g4b", dest="version", help="Bundle G4B")
    variants.add_argument("--g4d", action="store_const", const="g4d", dest="version", help="Bundle G4D")
    variants.add_argument("--g4e", action="store_const", const="g4e", dest="version", help="Bundle G4E")
    variants.add_argument("--g4f", action="store_const", const="g4f", dest="version", help="Bundle G4F")
    variants.add_argument("--g4g", action="store_const", const="g4g", dest="version", help="Bundle G4G")
    variants.add_argument("--g4h", action="store_const", const="g4h", dest="version", help="Bundle G4H")
    variants.add_argument("--g4i", action="store_const", const="g4i", dest="version", help="Bundle G4I")
    variants.add_argument("--g5", action="store_const", const="g5", dest="version", help="Bundle G5")
    variants.add_argument("--g51", action="store_const", const="g51", dest="version", help="Bundle G5.1")
    variants.add_argument("--g52", action="store_const", const="g52", dest="version", help="Bundle G5.2")
    variants.add_argument("--g53", action="store_const", const="g53", dest="version", help="Bundle G5.3")
    variants.add_argument(
        "--g54", action="store_const", const="g54", dest="version", help="Bundle G5.4 and G5.3 review"
    )
    variants.add_argument(
        "--g536", action="store_const", const="g536", dest="version", help="Compare eager and decode-only ACLGraph PCP4"
    )
    variants.add_argument("--g535", action="store_const", const="g535", dest="version", help="Bundle Qwen3 MoE PCP4")
    variants.add_argument(
        "--g534", action="store_const", const="g534", dest="version", help="Isolate KV preparation at 4096 tokens"
    )
    variants.add_argument(
        "--g533", action="store_const", const="g533", dest="version", help="Review TPOT and prefix cost offline"
    )
    variants.add_argument(
        "--g532", action="store_const", const="g532", dest="version", help="Confirm the PCP4 cutoff on new seeds"
    )
    variants.add_argument(
        "--g531",
        action="store_const",
        const="g531",
        dest="version",
        help="Study early PCP4 activation by load and length",
    )
    variants.add_argument(
        "--g530", action="store_const", const="g530", dest="version", help="Profile G5.30 early PCP4 mixed steps"
    )
    variants.add_argument(
        "--g529", action="store_const", const="g529", dest="version", help="Reverse G5.27 and compare both orders"
    )
    variants.add_argument(
        "--g528", action="store_const", const="g528", dest="version", help="Recheck G5.27 mixed decode gaps offline"
    )
    variants.add_argument(
        "--g527", action="store_const", const="g527", dest="version", help="Bundle G5.27 one versus two steps"
    )
    variants.add_argument(
        "--g526", action="store_const", const="g526", dest="version", help="Bundle G5.26 one versus four steps"
    )
    variants.add_argument(
        "--g525", action="store_const", const="g525", dest="version", help="Bundle the G5.25 4096/8192 comparison"
    )
    variants.add_argument(
        "--g524", action="store_const", const="g524", dest="version", help="Bundle the G5.24 Qwen prefix timing sweep"
    )
    variants.add_argument(
        "--g523", action="store_const", const="g523", dest="version", help="Bundle the G5.23 Qwen length sweep"
    )
    variants.add_argument(
        "--g522", action="store_const", const="g522", dest="version", help="Bundle the G5.22 offline target check"
    )
    variants.add_argument(
        "--g521", action="store_const", const="g521", dest="version", help="Bundle the G5.21 fixed width comparison"
    )
    variants.add_argument(
        "--g520", action="store_const", const="g520", dest="version", help="Bundle the G5.20 decode load comparison"
    )
    variants.add_argument(
        "--g519", action="store_const", const="g519", dest="version", help="Bundle G5.19 offline G5.18 review"
    )
    variants.add_argument(
        "--g518", action="store_const", const="g518", dest="version", help="Bundle G5.18 AllGather projection controls"
    )
    variants.add_argument(
        "--g517", action="store_const", const="g517", dest="version", help="Bundle G5.17 KV AllGather comparison"
    )
    variants.add_argument(
        "--g516", action="store_const", const="g516", dest="version", help="Bundle G5.16 repeated layer timing"
    )
    variants.add_argument(
        "--g515", action="store_const", const="g515", dest="version", help="Bundle G5.15 layer exchange controls"
    )
    variants.add_argument(
        "--g514", action="store_const", const="g514", dest="version", help="Bundle G5.14 prefix packing controls"
    )
    variants.add_argument(
        "--g513", action="store_const", const="g513", dest="version", help="Bundle G5.13 repeated PCP timing pairs"
    )
    variants.add_argument(
        "--g512", action="store_const", const="g512", dest="version", help="Bundle G5.12 KV readback control"
    )
    variants.add_argument(
        "--g511", action="store_const", const="g511", dest="version", help="Bundle G5.11 and G5.10 review"
    )
    variants.add_argument(
        "--g510", action="store_const", const="g510", dest="version", help="Bundle G5.10 and G5.9 review"
    )
    variants.add_argument(
        "--g59", action="store_const", const="g59", dest="version", help="Bundle G5.9 and G5.8 review"
    )
    variants.add_argument("--g58", action="store_const", const="g58", dest="version", help="Bundle G5.8")
    variants.add_argument("--g57", action="store_const", const="g57", dest="version", help="Bundle G5.7")
    variants.add_argument(
        "--g56", action="store_const", const="g56", dest="version", help="Bundle G5.6 and G5.5 review"
    )
    variants.add_argument("--g55", action="store_const", const="g55", dest="version", help="Bundle G5.5")
    variants.add_argument(
        "--g52-review", action="store_const", const="g52-review", dest="version", help="Bundle offline G5.2 review"
    )
    variants.add_argument(
        "--g51-review", action="store_const", const="g51-review", dest="version", help="Bundle offline G5.1 review"
    )
    variants.add_argument("--g4j", action="store_const", const="g4j", dest="version", help="Bundle G4J")
    variants.add_argument("--g4c", action="store_const", const="g4c", dest="version", help="Bundle G4C")
    variants.add_argument(
        "--native", action="store_const", const="native", dest="version", help="Bundle native PCP accuracy control"
    )
    parser.add_argument("--out", type=Path, help="New zip path")
    args = parser.parse_args()
    version = args.version or "g2"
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
                if path.suffix == ".sh":
                    # git archive can honor a Windows checkout's line-ending configuration.
                    contents = contents.replace(b"\r\n", b"\n")
                item.filename = base_name + "/" + path.relative_to(base).as_posix()
                archive.writestr(item, contents)
            if version in (
                "g55",
                "g56",
                "g57",
                "g58",
                "g59",
                "g510",
                "g511",
                "g512",
                "g513",
                "g514",
                "g515",
                "g516",
                "g517",
                "g518",
            ):
                # Pin the kernel to the same commit as the experiment, without replacing the installed plugin.
                kernel = "vllm_ascend/ops/triton/batch_invariant/matmul.py"
                src = subprocess.check_output(["git", "show", f"{revision}:{kernel}"], cwd=ROOT)
                archive.writestr(base_name + "/g55_triton.py", src)
            archive.writestr(base_name + "/REVISION", revision + "\n")
    print(f"{revision}  {dest.resolve()}")


if __name__ == "__main__":
    main()
