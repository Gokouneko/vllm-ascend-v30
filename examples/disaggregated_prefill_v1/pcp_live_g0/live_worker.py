# SPDX-License-Identifier: Apache-2.0
"""D-only extension for one isolated PR #19884 smoke run."""

from __future__ import annotations

import inspect
import json
import os
from pathlib import Path

from live_link import exchange, open_comm, save, stack

from vllm_ascend.worker.worker import NPUWorker


def describe(obj):
    cls = obj if isinstance(obj, type) else type(obj)
    try:
        source = inspect.getfile(cls)
    except (TypeError, OSError):
        source = None
    return {"class": cls.__module__ + "." + cls.__qualname__, "source": source}


def methods(obj, names):
    result = {}
    for name in names:
        method = getattr(type(obj), name, None)
        if callable(method):
            try:
                method = inspect.unwrap(method)
                result[name] = dict(
                    source=inspect.getfile(method),
                    line=getattr(getattr(method, "__code__", None), "co_firstlineno", None),
                    signature=str(inspect.signature(method)),
                )
            except (TypeError, ValueError, OSError):
                result[name] = {"source": None}
    return result


def owner_state(worker):
    import torch
    import torch.distributed as dist
    from vllm.distributed.parallel_state import get_dp_group, get_tp_group

    if not dist.is_initialized():
        raise RuntimeError("No default D process group")
    cfg = worker.vllm_config
    state = dict(
        pid=os.getpid(),
        visible=os.environ["ASCEND_RT_VISIBLE_DEVICES"],
        device=torch.npu.current_device(),
        world=dist.get_world_size(),
        rank=dist.get_rank(),
        group_id=id(dist.group.WORLD),
        tp=get_tp_group().world_size,
        dp=get_dp_group().world_size,
        pcp=getattr(cfg.parallel_config, "prefill_context_parallel_size", None),
        role=cfg.kv_transfer_config.kv_role,
        connector=cfg.kv_transfer_config.kv_connector,
    )
    if (
        state["world"],
        state["rank"],
        state["tp"],
        state["dp"],
        state["pcp"],
        state["role"],
        state["connector"],
    ) != (1, 0, 1, 1, 1, "kv_consumer", "MooncakeConnectorV1"):
        raise RuntimeError(f"Unsupported D topology: {state}")
    return state


def inspect_runner(worker):
    runner = worker.model_runner
    model = runner.get_model() if hasattr(runner, "get_model") else runner.model
    obj = dict(
        worker=describe(worker),
        base=describe(NPUWorker),
        runner=describe(runner),
        runner_methods=methods(
            runner,
            [
                "execute_model",
                "prepare_inputs",
                "_prepare_inputs",
                "_prepare_inputs_impl",
                "_model_forward",
                "sample",
                "sample_tokens",
            ],
        ),
        model=describe(model),
        attention=[],
    )
    for name, mod in model.named_modules():
        if "attn" not in name and "attention" not in name:
            continue
        impl = getattr(mod, "impl", None)
        if impl is None:
            continue
        item = dict(
            name=name,
            module=describe(mod),
            impl=describe(impl),
            methods=methods(impl, ["forward", "forward_impl", "do_kv_cache_update"]),
        )
        cache = getattr(mod, "kv_cache", None)
        if cache is not None:
            tensors = cache if isinstance(cache, (list, tuple)) else [cache]
            item["cache_shapes"] = [list(t.shape) for t in tensors if hasattr(t, "shape")]
        obj["attention"].append(item)
        if len(obj["attention"]) >= 2:
            break
    return obj


class LiveWorker(NPUWorker):
    def execute_model(self, scheduler_output, *args, **kwargs):
        original = super().execute_model

        def forward():
            return original(scheduler_output, *args, **kwargs)

        if getattr(self, "_g0_done", False):
            return forward()
        sizes = scheduler_output.num_scheduled_tokens
        full = [rid for rid, size in sizes.items() if size == 4096]
        if not full:
            return forward()
        # pcp_shadow/run.py starts the decoder in <out>/01-S.
        if Path.cwd().name != "01-S":
            raise RuntimeError("Expected the decoder to run in the smoke test's 01-S directory")
        folder = Path.cwd().parent / "g0"
        if not (folder / "armed.json").is_file():
            return forward()
        if len(full) != 1:
            raise RuntimeError("G0 needs exactly one complete append")
        self._g0_done = True
        info = dict(
            request=full[0],
            scheduled=sizes[full[0]],
            batch=sum(sizes.values()),
            runner_info=inspect_runner(self),
        )
        save(folder / "worker-entry.json", info)
        info["before"] = owner_state(self)
        _, pg, comm_class = stack()
        info.update(pg=describe(pg), comm=describe(comm_class))
        port = json.loads((folder / "armed.json").read_text())["port"]
        save(folder / "open.json", info)
        comm = open_comm(0, port)
        try:
            info["during"] = owner_state(self)
            if info["during"] != info["before"]:
                raise RuntimeError("D changed group during initialization")
            result, info["received_mib"] = exchange(comm, forward)
        finally:
            comm.close()
        info["after"] = owner_state(self)
        if info["after"] != info["before"]:
            raise RuntimeError("D changed group after the exchange")
        save(folder / "worker.json", info)
        return result
