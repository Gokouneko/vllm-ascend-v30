# SPDX-License-Identifier: Apache-2.0
"""Verify the installed Ascend scheduler against the checkout used for the experiment."""

import importlib.metadata
import importlib.util
import sys
from pathlib import Path


def main():
    print("Python", sys.version, sys.executable, flush=True)
    for package in (
        "vllm",
        "vllm-ascend",
        "torch",
        "torch-npu",
        "mooncake-transfer-engine",
        "httpx",
        "fastapi",
        "uvicorn",
        "anyio",
    ):
        try:
            print(package, importlib.metadata.version(package))
        except importlib.metadata.PackageNotFoundError:
            print(package, "no distribution metadata")
    for name in ("httpx", "fastapi", "anyio", "uvicorn", "torch_npu", "mooncake", "vllm", "vllm_ascend"):
        spec = importlib.util.find_spec(name)
        if not spec:
            raise SystemExit(f"Missing Python package {name}")
        print(name, spec.origin, flush=True)
    root = Path(__file__).resolve().parents[3]
    installed = Path(importlib.util.find_spec("vllm_ascend").origin).resolve().parent
    for path in ("ascend_config.py", "platform.py", "core/decoder_append_prefill_scheduler.py"):
        file = installed / path
        if not file.is_file() or file.read_bytes() != (root / "vllm_ascend" / path).read_bytes():
            raise SystemExit(f"{file} differs from this checkout. Install the branch in the active environment.")
    from mooncake.engine import TransferEngine
    from vllm.v1.core.sched.scheduler import Scheduler

    from vllm_ascend.ascend_config import SchedulerConfig

    for method in ("_get_local_prefix_cache_hit", "_handle_blocked_waiting_request", "_update_after_schedule"):
        if not hasattr(Scheduler, method):
            raise SystemExit(f"Installed vLLM lacks Scheduler.{method}. Use a compatible vLLM build for PR #19884.")
    parsed = SchedulerConfig.from_additional_config(
        {"scheduler_config": {"decoder_append_prefill_enable": True, "decoder_append_pcp_shadow": True}}
    )
    if not parsed.decoder_append_pcp_shadow:
        raise SystemExit("Ascend scheduler did not accept the shadow flag")
    print("Stack check passed", TransferEngine.__module__, flush=True)


if __name__ == "__main__":
    main()
