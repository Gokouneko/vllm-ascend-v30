# SPDX-License-Identifier: Apache-2.0
"""Load only the append-PCP worker code, retaining the site's installed Ascend plugin."""

from __future__ import annotations

import importlib
import sys
from pathlib import Path


def runtime_path():
    here = Path(__file__).resolve().parent
    for base in (here, here.parents[2] / "vllm_ascend" / "worker" if len(here.parents) >= 3 else here):
        if (base / "append_pcp" / "execution.py").is_file():
            return str(base)
    raise RuntimeError("Missing append_pcp worker code. Use the G2 archive or a complete repository checkout.")


def engine(component):
    base = runtime_path()
    sys.path.insert(0, base)
    try:
        module = importlib.import_module(f"append_pcp.{component}")
    finally:
        sys.path.remove(base)
    if Path(module.__file__).resolve().parent != Path(base) / "append_pcp":
        raise RuntimeError("A different append_pcp package was already loaded")
    return module
