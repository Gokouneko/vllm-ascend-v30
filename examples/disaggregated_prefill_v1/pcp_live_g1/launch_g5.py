# SPDX-License-Identifier: Apache-2.0
"""Exercise fixed-width PCP on resident decoders, sequentially or in disjoint G5.2 groups."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import shlex
import signal
import socket
import subprocess
import sys
import uuid
from argparse import Namespace
from pathlib import Path

import g2_client
import g52_plan
import launch_g1
from g1_verify import digest, require
from g5_plan import WAKE_MATCH, cache_salt, groups, resolve, save, topology, trial_dir, trials, wake_id, wake_prompt
from g5_sweeps import (
    CHUNK_STEPS,
    LONG_SWEEP_RULES,
    SWEEP_LENGTHS,
    chunk_stage,
    decoder_budget,
    fixed_width,
    phase_sweep,
)


def numbers(text):
    return [int(s) for s in text.split(",")]


def parse(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    variants = p.add_mutually_exclusive_group()
    variants.add_argument("--g51", action="store_true", help="Cover all four owners and three shard sizes")
    variants.add_argument("--g52", action="store_true", help="Run disjoint groups concurrently on 8 or 4 decoders")
    variants.add_argument("--g53", action="store_true", help="Replay G5.2 cases with native repeats and KV probes")
    variants.add_argument("--g54", action="store_true", help="Isolate projection padding and inspect layer zero")
    variants.add_argument("--g55", action="store_true", help="Test unpadded linear operators in mixed forward")
    variants.add_argument("--g56", action="store_true", help="Replay real native projections on one decoder")
    variants.add_argument("--g57", action="store_true", help="Replay output and gate_up projections on one D")
    variants.add_argument("--g58", action="store_true", help="Compare unpadded Triton and n6144 gates on live PCP")
    variants.add_argument("--g59", action="store_true", help="Run paired retrieval and latency checks on four D")
    variants.add_argument("--g526", action="store_true", help="Compare 8192 vs 4 x 2048 on matched PCP4 appends")
    variants.add_argument("--g527", action="store_true", help="Compare 8192 vs 2 x 4096 on matched PCP4 appends")
    p.add_argument(
        "--chunks", type=int, choices=(1, 2, 4), help="G5.26/27 schedule to run first (default 1). Both run."
    )
    p.add_argument(
        "--g530-profile",
        action="store_true",
        default=argparse.SUPPRESS,
        help="Pair sampled operator timings with uninstrumented early G5.27 controls",
    )
    p.add_argument(
        "--g531-trigger",
        action="store_true",
        default=argparse.SUPPRESS,
        help="Use G5.20 mixed loads to compare single-step local execution against early PCP4",
    )
    p.add_argument(
        "--g532-confirm",
        action="store_true",
        default=argparse.SUPPRESS,
        help="Validate the fixed 3072-token PCP4 cutoff with held-out inputs",
    )
    p.add_argument(
        "--g534-control",
        action="store_true",
        default=argparse.SUPPRESS,
        help="Compare local, early KV preparation with local append, and early PCP4 at 4096 tokens",
    )
    p.add_argument("--g535-moe", action="store_true", default=argparse.SUPPRESS, help="Use Qwen3-30B-A3B BF16 replicas")
    p.add_argument("--g540-load", action="store_true", default=argparse.SUPPRESS, help="G5.40 helper decode sweep")
    p.add_argument(
        "--g540-reverse-arms",
        action="store_true",
        default=argparse.SUPPRESS,
        help="Reverse B1/PCP4 trial order on the G5.40 validation grid",
    )
    p.add_argument(
        "--g540-match-3h",
        action="store_true",
        default=argparse.SUPPRESS,
        help="Compare 4/5 helper streams at 3072 with the three-hour run's deployment capacity",
    )
    reuse = p.add_mutually_exclusive_group()
    reuse.add_argument(
        "--fixed-reuse",
        action="store_true",
        default=argparse.SUPPRESS,
        help="G5.40 only: probe the cached append prompt with a fixed follow-up after timing",
    )
    reuse.add_argument(
        "--answer-reuse",
        action="store_true",
        default=argparse.SUPPRESS,
        help="G5.40 only: retain the first generated six-digit answer in a 32-token follow-up prefix",
    )
    p.add_argument(
        "--owner-loads",
        type=numbers,
        default=argparse.SUPPRESS,
        help="G5.40 owner decode streams, increasing subset of 2,4,8,16,24,32. Default 2,24,32, including smoke.",
    )
    p.add_argument(
        "--helper-loads",
        type=numbers,
        default=argparse.SUPPRESS,
        help="G5.40 streams per helper, increasing subset of 0,1,2,3,4,5,6,8,16,24. Default 0,4,16.",
    )
    p.add_argument(
        "--g539-chunked", action="store_true", default=argparse.SUPPRESS, help="G5.39 PCP4 with decoder chunks"
    )
    p.add_argument(
        "--schedules", type=numbers, default=argparse.SUPPRESS, help="G5.39 step counts in launch order, default 1,2,4"
    )
    p.add_argument(
        "--with-eager", action="store_true", default=argparse.SUPPRESS, help="G5.39 also repeat every schedule in Eager"
    )
    p.add_argument(
        "--four-streams",
        action="store_true",
        default=argparse.SUPPRESS,
        help="G5.38/39: six seeds, four background decodes, last D device initiates all PCP4 trials",
    )
    p.add_argument(
        "--single-owner",
        dest="g538_single_owner",
        action="store_true",
        default=argparse.SUPPRESS,
        help="G5.38 only: keep four and sixteen background decodes but let only the last D device initiate",
    )
    p.add_argument(
        "--g538-sweep",
        action="store_true",
        default=argparse.SUPPRESS,
        help="G5.38 matched graph-only PCP4 across append lengths (optional --lengths 2048,3072,4096,6144,8192)",
    )
    p.add_argument(
        "--g537-frequency",
        action="store_true",
        default=argparse.SUPPRESS,
        help="G5.37 repeated PCP4 and local branches on one hot prefix (ACLGraph only)",
    )
    p.add_argument(
        "--g536-graph",
        action="store_true",
        default=argparse.SUPPRESS,
        help="Compare eager and decode-only ACLGraph deployments on the G5.35 matrix",
    )
    p.add_argument(
        "--graph-first",
        action="store_true",
        default=argparse.SUPPRESS,
        help="G5.36 only, launch the graph deployment first and then the eager control",
    )
    p.add_argument(
        "--smoke",
        dest="g535_smoke",
        action="store_true",
        default=argparse.SUPPRESS,
        help="Use the single-owner smoke matrix. G5.40 uses the same owner loads as the full run.",
    )
    p.add_argument("--gpu-memory-utilization", type=float, default=argparse.SUPPRESS, help="G5.35/36 replica fraction")
    p.add_argument(
        "--low-memory",
        dest="g536_low_memory",
        action="store_true",
        default=argparse.SUPPRESS,
        help="G5.36 only, bound decoder KV and HCCL buffers and keep audit references on CPU",
    )
    variants.add_argument("--g525", action="store_true", help="Compare 4096/8192 with prime and append PCP4")
    variants.add_argument("--g524", action="store_true", help="Compare prime and append prefix transfer on PCP4")
    variants.add_argument("--g523", action="store_true", help="Compare 2048/3072/4096 on the same two owners")
    variants.add_argument("--g521", action="store_true", help="Compare local, two and four ranks per input")
    variants.add_argument(
        "--g520", action="store_true", help="Interleave 4 and 16 decode streams with default PCP projections"
    )
    variants.add_argument("--g518", action="store_true", help="Compare default and n6144 AllGather projections")
    variants.add_argument("--g517", action="store_true", help="Compare per-layer KV broadcasts with HCCL AllGather")
    variants.add_argument("--g516", action="store_true", help="Repeat layer-wise PCP and time append phases")
    variants.add_argument("--g515", action="store_true", help="Isolate marker polling and layer-wise synchronization")
    variants.add_argument("--g514", action="store_true", help="Compare logical KV page runs and four-layer broadcasts")
    variants.add_argument("--g513", action="store_true", help="Repeat balanced timing pairs without prefix diagnostics")
    variants.add_argument(
        "--g512", action="store_true", help="Pair full and disabled debug KV readback on fixed groups"
    )
    variants.add_argument("--g511", action="store_true", help="Compare per-tensor and batched full KV readback")
    variants.add_argument("--g510", action="store_true", help="Compare per-trial and resident HCCL links on four D")
    p.add_argument("--no-split-k", action="store_true", help="G5.7: omit explicit FP32 partial sums")
    p.add_argument("--tile-k", type=numbers, help="G5.6 K block sizes, default 64,128,256")
    p.add_argument("--linear-backend", choices=("triton", "ascendc"), help="Defaults to triton. Ascend C is G5.5 only")
    p.add_argument("--exp-dir", type=Path, help="Working pcp_shadow directory")
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--p-device", type=int, default=8)
    p.add_argument("--devices", type=numbers, help="Ordered physical D devices (G5 0..7, G5.1 0..3)")
    p.add_argument("--owners", default="all", help="Comma-separated physical initiators, default all")
    p.add_argument("--rules", help="Exact new tokens:PCP width table (G5 default 2048:2,4096:4)")
    p.add_argument("--lengths", type=numbers, help="New tokens to test, default all rule keys")
    p.add_argument(
        "--background", type=int, help="Owner streams (default 8, G5.20 uses 4/16, G5.21/23/24/25/26/27 use 16)"
    )
    p.add_argument("--bg-output", type=int)
    p.add_argument("--pad-projections", action="store_true", help="Accuracy control with native dense row counts")
    p.add_argument("--port", type=int, default=19000)
    p.add_argument("--kv-port", type=int, default=36000)
    p.add_argument("--link-port", type=int, default=29587)
    p.add_argument("--seed", type=int, help="Input seed (G5 19884, G5.1 19885, G5.2 base 19886)")
    p.add_argument("--startup-timeout", type=int, default=900)
    p.add_argument("--timeout", type=int, default=600)
    p.add_argument("--dry-run", action="store_true")
    p.set_defaults(experiment="G5", served_name="qwen", async_scheduling=False, connector="v1", wake_match=WAKE_MATCH)
    a = p.parse_args(argv)
    frequency = getattr(a, "g537_frequency", False)
    sweep = getattr(a, "g538_sweep", False)
    four_streams = vars(a).pop("four_streams", False)
    single_owner = getattr(a, "g538_single_owner", False)
    if getattr(a, "g540_load", False):
        from g540_plan import DEFAULT_HELPER_LOADS, DEFAULT_OWNER_LOADS

        if not sweep or four_streams or getattr(a, "g539_chunked", False):
            p.error("Use run_g540.sh with a single-step graph sweep")
        smoke = getattr(a, "g535_smoke", False)
        if not smoke:
            a.g538_single_owner = True
        # Resolve at launch only. Older archives without owner_loads must
        # still replay their original four-stream smoke or 4/16 sweep.
        if 8192 in (a.lengths or []) and not hasattr(a, "owner_loads"):
            p.error(
                "Select --owner-loads explicitly for 8192. Use run_g540_validate.sh --8192 for the 4-stream profile"
            )
        a.owner_loads = getattr(a, "owner_loads", list(DEFAULT_OWNER_LOADS))
        a.helper_loads = getattr(a, "helper_loads", list(DEFAULT_HELPER_LOADS))
        if a.lengths is None:
            a.lengths = [4096] if smoke else [2048, 3072, 4096]
    elif hasattr(a, "g540_match_3h"):
        p.error("--g540-match-3h requires run_g540.sh")
    elif hasattr(a, "g540_reverse_arms"):
        p.error("--g540-reverse-arms requires run_g540.sh")
    elif any(hasattr(a, key) for key in ("helper_loads", "owner_loads", "fixed_reuse", "answer_reuse")):
        p.error("--helper-loads, --owner-loads, --fixed-reuse and --answer-reuse require run_g540.sh")
    if sum((four_streams, single_owner, getattr(a, "g535_smoke", False))) > 1:
        p.error("Choose only one of --four-streams, --single-owner and --smoke")
    if single_owner and (not sweep or getattr(a, "g539_chunked", False)):
        p.error("--single-owner requires run_g538.sh")
    if four_streams:
        if not sweep:
            p.error("--four-streams requires run_g538.sh or run_g539.sh")
        if getattr(a, "g539_chunked", False):
            a.g539_four_streams = True
        else:
            a.g538_four_streams = True
    if getattr(a, "g539_chunked", False):
        from g539_plan import order_for

        if not sweep or a.chunks is not None or a.lengths not in (None, [8192]):
            p.error("Use run_g539.sh with one 8192-token append and --schedules instead of --chunks")
        a.lengths = [8192]
        a.with_eager = getattr(a, "with_eager", False)
        a.schedules = getattr(a, "schedules", [1, 2, 4])
        try:
            a.deployment_order = order_for(a.schedules, a.with_eager)
        except ValueError as exc:
            p.error(str(exc))
        a.chunks = a.schedules[0]
    elif hasattr(a, "schedules") or hasattr(a, "with_eager"):
        p.error("--schedules and --with-eager require G5.39")
    if sweep and frequency:
        p.error("Select either G5.37 frequency or G5.38 lengths")
    if frequency or sweep:
        if not (getattr(a, "g536_graph", False) and getattr(a, "g536_low_memory", False)) or getattr(
            a, "graph_first", False
        ):
            p.error("G5.37/38/39 require --g536-graph --low-memory, omit --graph-first")
        a.g536_mode = "graph"
    if a.bg_output is None:
        a.bg_output = 256 if frequency else 128
    stage = chunk_stage(vars(a))
    if getattr(a, "g536_graph", False):
        if not getattr(a, "g535_moe", False):
            p.error("--g536-graph requires --g535-moe")
        if getattr(a, "g536_low_memory", False) and not hasattr(a, "gpu_memory_utilization"):
            a.gpu_memory_utilization = 0.975
    elif getattr(a, "g536_low_memory", False):
        p.error("--low-memory requires --g536-graph")
    elif getattr(a, "graph_first", False):
        p.error("--graph-first requires --g536-graph")
    if getattr(a, "g535_moe", False):
        if not getattr(a, "g534_control", False):
            p.error("--g535-moe requires the --g534-control matrix")
        if not 0 < getattr(a, "gpu_memory_utilization", 0.9) <= 1:
            p.error("Expected 0 < --gpu-memory-utilization <= 1")
    elif getattr(a, "g535_smoke", False) or hasattr(a, "gpu_memory_utilization"):
        p.error("--smoke and --gpu-memory-utilization require --g535-moe")
    if getattr(a, "g534_control", False):
        from g5_sweeps import CONTROL_LENGTHS, CONTROL_RULES, CONTROL_SEED

        if not getattr(a, "g531_trigger", False) or getattr(a, "g532_confirm", False):
            p.error("--g534-control requires --g531-trigger without --g532-confirm")
        if a.seed is None:
            a.seed = CONTROL_SEED
        if sweep:
            from g5_sweeps import MOE_LENGTHS
            from g538_plan import model_len
            from g538_plan import rules as length_rules

            if a.lengths is None:
                a.lengths = list(MOE_LENGTHS)
            try:
                selected_rules = length_rules(a.lengths)
            except ValueError as exc:
                p.error(str(exc))
            if a.rules is None:
                a.rules = selected_rules
            a.g538_max_len = model_len(a.lengths)
        if a.rules is None:
            a.rules = CONTROL_RULES
        if a.lengths is None:
            a.lengths = list(CONTROL_LENGTHS)
    if getattr(a, "g532_confirm", False):
        from g5_sweeps import CONFIRM_LENGTHS, CONFIRM_RULES, CONFIRM_SEED

        if not getattr(a, "g531_trigger", False):
            p.error("--g532-confirm requires --g531-trigger")
        if a.seed is None:
            a.seed = CONFIRM_SEED
        if a.rules is None:
            a.rules = CONFIRM_RULES
        if a.lengths is None:
            a.lengths = list(CONFIRM_LENGTHS)
    if getattr(a, "g531_trigger", False):
        from g5_sweeps import LENGTHS, TRIGGER_RULES

        if not a.g520:
            p.error("--g531-trigger requires --g520")
        if a.rules is None:
            a.rules = TRIGGER_RULES
        if a.lengths is None:
            a.lengths = list(LENGTHS)
    if getattr(a, "g530_profile", False) and stage != "g527":
        p.error("--g530-profile requires --g527")
    if stage:
        from g526_plan import threshold

        a.chunks = a.chunks or 1
        if stage != "g539_chunked" and a.chunks not in (1, CHUNK_STEPS[stage]):
            p.error(f"--{stage} requires --chunks 1 or {CHUNK_STEPS[stage]}")
        a.long_prefill_token_threshold = threshold(a.chunks)
    elif a.chunks is not None:
        p.error("--chunks requires --g526 or --g527")
    else:
        del a.chunks
    if fixed_width(vars(a)):
        if a.background is not None or a.linear_backend is not None:
            p.error("This width experiment fixes 16 decode streams and uses only the original linear projections")
        a.background = 16
        if a.lengths is None:
            a.lengths = next((list(lengths) for key, lengths in SWEEP_LENGTHS.items() if vars(a)[key]), None)
        a.linear_backend = "original"
    elif a.g520:
        if a.background is not None or a.linear_backend is not None:
            p.error("G5.20 fixes both decode loads and uses only the original linear projections")
        a.linear_backend = "original"
    elif a.background is None:
        a.background = 8
    if a.no_split_k and not a.g57:
        p.error("--no-split-k requires --g57")
    if a.g56 or a.g57:
        import g56_plan

        a.linear_backend = a.linear_backend or "triton"
        if a.g56 and a.tile_k is None:
            a.tile_k = [64, 128, 256]
        a.devices = [7] if a.devices is None else a.devices
        a.rules = a.rules or g56_plan.RULES
    elif a.tile_k is not None:
        p.error("--tile-k requires --g56")
    elif (
        a.g55
        or a.g58
        or a.g59
        or a.g510
        or a.g511
        or a.g512
        or a.g513
        or a.g514
        or a.g515
        or a.g516
        or a.g517
        or a.g518
    ):
        if (
            a.g58 or a.g59 or a.g510 or a.g511 or a.g512 or a.g513 or a.g514 or a.g515 or a.g516 or a.g517 or a.g518
        ) and a.linear_backend == "ascendc":
            p.error("G5.8 through G5.18 require the triton backend")
        a.linear_backend = a.linear_backend or "triton"
    elif a.linear_backend and not (a.g520 or fixed_width(vars(a))):
        p.error("--linear-backend requires an experiment from --g55 through --g518")
    if a.g51:
        import g51_verify

    replay = (
        a.g53
        or a.g54
        or a.g55
        or a.g56
        or a.g57
        or a.g58
        or a.g59
        or a.g510
        or a.g511
        or a.g512
        or a.g513
        or a.g514
        or a.g515
        or a.g516
        or a.g517
        or a.g518
        or a.g520
        or fixed_width(vars(a))
    )
    if a.devices is None:
        a.devices = list(range(4, 8)) if replay else list(range(4 if a.g51 else 8))
    if a.rules is None:
        a.rules = g51_verify.RULES if a.g51 else g52_plan.RULES
        a.rules = next((rules for key, rules in LONG_SWEEP_RULES.items() if vars(a)[key]), a.rules)
    if a.seed is None:
        a.seed = 19886 if a.g52 or replay else 19885 if a.g51 else 19884
    a.model = a.model.expanduser().resolve()
    a.out = a.out.expanduser().resolve()
    here = launch_g1.HERE.parent / "pcp_shadow"
    a.exp_dir = (a.exp_dir or (here if here.is_dir() else launch_g1.SITE)).expanduser().resolve()
    try:
        a.owners = a.devices if a.owners == "all" else numbers(a.owners)
        rules = groups.parse_rules(a.rules)
        for length in rules:
            g2_client.validate_suffix(length, "G5")
        a.lengths = a.lengths or ([2048] if a.g52 and len(a.devices) == 4 else list(rules))
        a.budget = decoder_budget(
            a.lengths, getattr(a, "owner_loads", None), match_3h=getattr(a, "g540_match_3h", False)
        )
        a.nonce = uuid.uuid4().hex
        a.d_device = a.devices[0]
        require(min(a.startup_timeout, a.timeout, a.seed) > 0, "Timeouts and seed must be positive")
        require((a.g520 or 1 <= a.background <= 16) and 32 < a.bg_output <= 24320, "Invalid background or bg-output")
        sequence = trials(vars(a))
        if getattr(a, "g536_low_memory", False):
            from g536_config import HCCL_MB, memory_plan

            # Never increase an existing, smaller HCCL budget on a shared host.
            a.g536_memory = memory_plan(sequence, min(HCCL_MB, int(os.getenv("HCCL_BUFFSIZE", str(HCCL_MB)))))
        if a.g51:
            g51_verify.check_plan(vars(a))
        if a.g52:
            g52_plan.waves(vars(a))
        ports(a, sequence)
    except ValueError as exc:
        p.error(str(exc))
    if not a.dry_run and not (a.model / "config.json").is_file():
        p.error(f"Missing {a.model}/config.json")
    if getattr(a, "g535_moe", False):
        from g535_model import MAX_LEN, inspect_model

        if not a.dry_run or (a.model / "config.json").exists():
            try:
                a.g535_checkpoint = inspect_model(a.model, max_len=getattr(a, "g538_max_len", MAX_LEN))
            except (OSError, ValueError, KeyError, TypeError, IndexError, AttributeError) as exc:
                p.error(f"G5.35 model check failed: {exc}")
    for module in ("run", "bench", "report", "check_env"):
        if not (a.exp_dir / f"{module}.py").is_file():
            p.error(f"Expected pcp_shadow under {a.exp_dir}. Set --exp-dir.")
    sys.path.insert(0, str(a.exp_dir))
    return a


def ports(a, sequence):
    values = list(range(a.port, a.port + 1 + 2 * len(a.devices)))
    values.extend(a.kv_port + 100 * i + j for i in range(1 + len(a.devices)) for j in (0, 1))
    values.extend(t["port"] for t in sequence if t["mode"] == "C" or t.get("prepare_only"))
    require(
        len(set(values)) == len(values) and min(values) >= 1024 and max(values) <= 65535,
        "Choose disjoint HTTP, KV and link ports in 1024..65535",
    )
    return values


def proxy_port(a, device):
    i = a.devices.index(device)
    return a.port + (2 * i + 1 if i else 0)


def services(a):
    """One shared producer. Each consumer has a private pinned proxy and a unique KV endpoint."""
    import run

    result = {"prefiller": run.services(a, "S")["prefiller"]}
    for i, device in enumerate(a.devices):
        template = run.services(a, "S")
        d = template["decoder"][0]
        port = a.port + 2 + 2 * i
        d[d.index("--port") + 1] = str(port)
        j = d.index("--kv-transfer-config") + 1
        kv = json.loads(d[j])
        kv.update(engine_id=str(i + 1), kv_port=a.kv_port + (i + 1) * 100)
        d[j] = json.dumps(kv)
        d.extend(["--worker-cls", "g5_worker.G5Worker"])
        if chunk_stage(vars(a)) and a.long_prefill_token_threshold:
            d.extend(["--long-prefill-token-threshold", str(a.long_prefill_token_threshold)])
        result[f"d{device}"] = (d, device, f"http://{run.HOST}:{port}/health")
        proxy = template["proxy"][0]
        proxy[proxy.index("--port") + 1] = str(proxy_port(a, device))
        proxy[proxy.index("--decoder-ports") + 1] = str(port)
        result[f"proxy{device}"] = (proxy, None, f"http://{run.HOST}:{proxy_port(a, device)}/healthcheck")
    if getattr(a, "g535_moe", False):
        from g535_model import MAX_LEN, configure_services

        configure_services(
            result, getattr(a, "gpu_memory_utilization", None), max_len=getattr(a, "g538_max_len", MAX_LEN)
        )
    if getattr(a, "g536_graph", False):
        import g536_config

        require(hasattr(a, "g536_mode"), "Select the G5.36 deployment before building services")
        g536_config.configure_services(
            result,
            a.g536_mode,
            g536_config.four_streams_only(vars(a)),
            getattr(a, "g536_memory", None),
            frequency=getattr(a, "g537_frequency", False),
            owner_loads=getattr(a, "owner_loads", None),
        )
    return result


async def wake(a, trial, device, folder):
    """Give the isolated helper D a local step boundary. It must finish its own request after helping."""
    import httpx
    from bench import read_stream

    rid = wake_id(vars(a), trial, device)
    row = dict(request_id=rid, role="bg", arm="S", chunks=[], first_ns=None, done_ns=None, final_route=None)
    payload = dict(
        model=a.served_name,
        prompt=wake_prompt(rid),
        cache_salt=rid,
        temperature=0,
        ignore_eos=True,
        n=1,
        return_token_ids=True,
        add_special_tokens=False,
        stream=True,
        stream_options={"include_usage": True},
        max_tokens=8,
    )
    url = f"http://127.0.0.1:{proxy_port(a, device)}"
    async with httpx.AsyncClient(base_url=url, trust_env=False, timeout=a.timeout * 4) as client:
        await read_stream(client, payload, {"X-Request-Id": rid}, row, [])
    receipt = {k: row[k] for k in ("request_id", "response_id", "n_tokens", "final_route")}
    save(folder / f"wake-{device}.json", dict(**receipt, prompt_sha256=digest(payload["prompt"])))


async def execute_trial(a, trial, route, folder):
    participants, receipts = route, folder
    if trial.get("prepare_only"):
        # Only the prefix uses the four-card group. Keep the owner request local.
        participants = topology(vars(a)).route(route.owner, route.tokens)
        if not a.g534_control or route.width != 1 or participants.width != 4:
            raise ValueError("Invalid G5.34 preparation control")
        receipts = folder / "prepare"
        receipts.mkdir()
    if not a.g52:
        save(a.out / "current.json", dict(index=trial["index"]))
    jobs = {d: asyncio.create_task(wake(a, trial, d, receipts)) for d in participants.order[1:]}

    async def owner():
        loop = asyncio.get_running_loop()
        deadline = loop.time() + a.timeout
        while pending := [d for d in jobs if not (receipts / f"join-{d}.json").is_file()]:
            if loop.time() >= deadline:
                raise TimeoutError(f"Missing G5 helper joins from devices {pending}")
            for device, job in jobs.items():
                if job.done():
                    job.result()
                    raise RuntimeError(f"D{device} completed the wake request without joining PCP")
            await asyncio.sleep(0.01)
        client = Namespace(**vars(a))
        if a.g520:
            client.background = trial["background"]
        if "seed" in trial:
            client.seed = trial["seed"]
        elif a.g52:
            client.seed = g52_plan.seed_for(vars(a), trial)
        client.port = proxy_port(a, route.owner)
        client.link_port = trial["port"]
        if getattr(a, "g540_load", False):
            client.helper_load = trial["helper_load"]
            client.g540_helpers = {d: proxy_port(a, d) for d in a.devices if d != route.owner}
            client.helper_wakes = list(jobs.values())
        benchmark = g2_client.benchmark
        if getattr(a, "g537_frequency", False):
            from g537_client import benchmark

            client.injections = trial["injections"]
        return await benchmark(
            client, trial["mode"], folder, cache_salt=cache_salt(a.nonce, trial["index"]), suffix=route.tokens
        )

    task = asyncio.create_task(owner())
    tasks = [task, *jobs.values()]
    try:
        await asyncio.wait_for(asyncio.gather(*tasks), timeout=a.timeout * 5)
        return task.result()
    finally:
        for job in tasks:
            if not job.done():
                job.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)


async def execute_wave(a, jobs):
    tasks = [asyncio.create_task(execute_trial(a, *job)) for job in jobs]
    try:
        return await asyncio.gather(*tasks)
    finally:
        for task in tasks:
            if not task.done():
                task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)


def run_matrix(a, sequence, pool):
    from g5_verify import verify_trial
    from report import read_shadow

    if getattr(a, "g537_frequency", False):
        from g537_verify import verify_trial
    elif chunk_stage(vars(a)):
        from g526_evidence import verify_trial
        from g526_plan import step_folders
    elif a.g525:
        from g525_verify import verify
    elif a.g524:
        from g524_verify import verify
    elif a.g523:
        from g523_verify import verify
    elif a.g521:
        from g521_verify import verify
    elif getattr(a, "g535_moe", False):
        from g535_verify import verify
    elif getattr(a, "g534_control", False):
        from g534_verify import verify
    elif getattr(a, "g532_confirm", False):
        from g532_verify import verify
    elif getattr(a, "g531_trigger", False):
        from g531_verify import verify
    elif a.g520:
        from g520_verify import verify
    elif a.g518:
        from g518_verify import verify
    elif a.g517:
        from g517_verify import verify
    elif a.g516:
        from g516_verify import verify
    elif a.g515:
        from g515_verify import verify
    elif a.g514:
        from g514_verify import verify
    elif a.g513:
        from g513_verify import verify
    elif a.g512:
        from g512_verify import verify
    elif a.g511:
        from g511_verify import verify
    elif a.g510:
        from g510_verify import verify
    elif a.g59:
        from g59_verify import verify
    elif a.g58:
        from g58_verify import verify
    elif a.g57:
        from g57_verify import verify
    elif a.g56:
        from g56_verify import verify
    elif a.g55:
        from g55_verify import verify
    elif a.g54:
        from g54_verify import verify
    elif a.g53:
        from g53_verify import verify
    elif a.g52:
        from g52_verify import verify
    elif a.g51:
        from g51_verify import verify
    else:
        from g5_verify import verify

    batches = g52_plan.waves(vars(a)) if a.g52 else [[trial] for trial in sequence]
    for number, wave in enumerate(batches):
        jobs = []
        for trial in wave:
            route = resolve(pool, trial, trial["suffix"])
            folder = trial_dir(a.out, trial)
            folder.mkdir()
            if getattr(a, "g537_frequency", False):
                for i in range(trial["injections"]):
                    (folder / f"event-{i:02d}").mkdir()
            if chunk_stage(vars(a)) and a.chunks > 1:
                for step_folder in step_folders(folder, trial):
                    step_folder.mkdir()
            print(f"{folder.name} group={route.members} order={route.order} local={route.shard}", flush=True)
            jobs.append((trial, route, folder))
        if a.g52:
            save(a.out / "current.json", g52_plan.selection(number, wave, pool))
        results = asyncio.run(execute_wave(a, jobs))
        for (trial, route, folder), rows in zip(jobs, results):
            save(folder / "shadow.json", read_shadow(a.out / f"d{route.owner}.log", rows))
            record, turns = verify_trial(a.out, vars(a), trial)
            if getattr(a, "g540_load", False):
                from g540_verify import check_helpers

                check_helpers(folder, vars(a), trial, turns["append"])
            if getattr(a, "g536_graph", False) and not getattr(a, "g537_frequency", False):
                from g536_verify import check_receipt

                check_receipt(folder, vars(a), trial)
            save(folder / "checked.json", record)
            if getattr(a, "g536_low_memory", False) and trial["warmup"] and not sequence[trial["index"] + 1]["warmup"]:
                stage = (
                    "G540"
                    if getattr(a, "g540_load", False)
                    else "G539"
                    if getattr(a, "g539_chunked", False)
                    else "G538"
                    if getattr(a, "g538_sweep", False)
                    else "G536"
                )
                print(f"{stage}_MEMORY_WARMUP_OK mode={a.g536_mode} trials={trial['index'] + 1}", flush=True)
    if chunk_stage(vars(a)) or getattr(a, "g536_graph", False):
        # Verify from the parent directory after releasing the deployment's services.
        return None
    return verify(a.out)


def main(argv=None):
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    a = parse(argv)
    if getattr(a, "g536_graph", False):
        from g536_run import compare

        return compare(a, run_deployment)
    if chunk_stage(vars(a)):
        from g526_run import compare

        return compare(a, run_deployment)
    return run_deployment(a)


def run_deployment(a):
    import run

    spec = vars(a)
    pool = topology(spec)
    sequence = trials(spec)
    commands = services(a)
    label = next(
        (
            v.upper()
            for v in (
                "g51",
                "g52",
                "g53",
                "g54",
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
                "g520",
                "g521",
                "g523",
                "g524",
                "g525",
                *CHUNK_STEPS,
            )
            if spec[v]
        ),
        "G5",
    )
    if spec.get("g530_profile"):
        label = "G530"
    if spec.get("g540_load"):
        label = "G540_SMOKE" if spec.get("g535_smoke") else "G540"
    elif spec.get("g539_chunked"):
        label = "G539_SMOKE" if spec.get("g535_smoke") else "G539"
    elif spec.get("g538_sweep"):
        label = "G538_SMOKE" if spec.get("g535_smoke") else "G538"
    elif spec.get("g537_frequency"):
        label = "G537_SMOKE" if spec.get("g535_smoke") else "G537"
    elif spec.get("g536_graph"):
        label = ("G536_SMOKE_" if spec.get("g535_smoke") else "G536_") + a.g536_mode.upper()
    elif spec.get("g535_moe"):
        label = "G535_SMOKE" if spec.get("g535_smoke") else "G535"
    elif spec.get("g534_control"):
        label = "G534"
    elif spec.get("g531_trigger"):
        label = "G532" if spec.get("g532_confirm") else "G531"
    retrieval = any(spec.get(f"g5{i}") for i in range(9, 28))
    config = "widths=1,2,4 background=16" if a.g521 or a.g523 else f"rules={a.rules}"
    if spec.get("g540_load"):
        from g540_plan import coverage

        owner_loads = sorted({t["background"] for t in sequence})
        print(coverage(a.lengths, owner_loads, a.helper_loads))
        print(
            f"Peak background streams: {max(owner_loads)} owner + 3 x {max(a.helper_loads)} helpers "
            f"= {max(owner_loads) + 3 * max(a.helper_loads)}"
        )
        config += f" owner=D{a.devices[-1]} owner_loads={owner_loads} streams_per_helper={a.helper_loads}"
        reuse = "fixed" if spec.get("fixed_reuse") else "conversation"
        config += " reuse=answer" if spec.get("answer_reuse") else f" reuse={reuse}"
    if spec.get("g539_chunked"):
        config = f"mode={a.g536_mode} chunks={a.chunks} threshold={a.long_prefill_token_threshold}"
    elif phase_sweep(spec):
        config = "widths=1,4 background=16"
    print(f"{label} seed={a.seed} trials={len(sequence)} {config}", flush=True)
    for width in (4,) if phase_sweep(spec) else sorted(set(pool.rules.values())):
        print(f"PCP{width} {pool.groups(width)}")
    if a.g52:
        for number, wave in enumerate(g52_plan.waves(spec)):
            print(f"wave={number} {wave[0]['mode']} suffix={wave[0]['suffix']} owners={[t['owner'] for t in wave]}")
    for t in sequence:
        route = resolve(pool, t, t["suffix"])
        detail = f" source=D{t['source']} seed={t['seed']} arm={t['arm']}" if "arm" in t else ""
        if fixed_width(spec):
            detail += f" background={t['background']} width={route.width}"
        elif a.g520:
            detail += f" background={t['background']}"
        if spec.get("g540_load"):
            detail += f" streams_per_helper={t['helper_load']}"
        if "variant" in t:
            detail += f" variant={t['variant']}"
        if "check" in t:
            detail += f" check={t['check']}"
        if "hot_method" in t:
            detail += f" poll_ms={t['poll_ms']} hot_method={t['hot_method']}"
        if "prefix_method" in t:
            detail += f" prefix_method={t['prefix_method']}"
        if chunk_stage(vars(a)):
            detail += f" steps={a.chunks} step_tokens={t['suffix'] // a.chunks} step_shard={route.shard // a.chunks}"
        if "prefix_phase" in t:
            detail += f" prefix_phase={t['prefix_phase']}"
        if "prefix_audit" in t:
            detail += f" slot={t['slot']} prefix_audit={t['prefix_audit']}"
        if spec.get("g534_control"):
            detail += f" prepare_only={t['prepare_only']}"
        if spec.get("g537_frequency"):
            detail += f" injections={t['injections']}"
        if retrieval:
            detail += f" iteration={t['iteration']} warmup={t['warmup']}"
        if spec.get("g530_profile"):
            from g530_plan import selected_layers

            layers = selected_layers(spec, t)
            detail += f" profile_layers={','.join(map(str, layers)) if layers else 'off'}"
        print(f"{trial_dir(a.out, t).name} order={route.order} shard={route.shard}{detail}")
    if chunk_stage(vars(a)) and not spec.get("g539_chunked"):
        print(f"G5.{label[2:]} {a.chunks} x {8192 // a.chunks}: 10 warm-up, 72 timing, 24 audit and 1 drain trial")
    if a.g525:
        print("G5.25 lengths=4096,8192: 20 warm-up, 144 timing, 48 audit and 1 drain trial")
    if a.g524:
        print("G5.24 lengths=2048,3072,4096: 30 warm-up, 216 timing, 72 audit and 1 drain trial")
    if a.g523:
        print("G5.23 lengths=2048,3072,4096: 30 warm-up, 216 timing, 72 audit and 3 drain trials")
    if a.g521:
        print("G5.21 original projections, 16 streams: 20 warm-up, 144 timing, 48 audit and 3 drain trials")
    if spec.get("g535_moe"):
        stage_name = f"G5.{label[2:4]}"
        print(f"{stage_name} Qwen3-30B-A3B BF16, 48 layers, 32 query / 4 KV heads, TP=1, local experts, 768 MiB prefix")
        print("Each P/D device holds a full replica (~56.9 GiB for weights alone).")
        if "g535_checkpoint" not in spec:
            print("Preview only. The local checkpoint has not been checked.")
        if spec.get("g538_sweep"):
            method = f"{a.chunks}-step" if spec.get("g539_chunked") else "Single-step"
            print(
                f"{method} PCP4 lengths={a.lengths} background={sorted({t['background'] for t in sequence})} "
                f"max_model_len={a.g538_max_len} D_budget={a.budget} "
                f"warmup={sum(t['warmup'] for t in sequence)} "
                f"timing={sum(not t['warmup'] and not t['prefix_audit'] for t in sequence)} "
                f"audits={sum(not t['warmup'] and t['slot'] == 'audit' for t in sequence)} drain=1"
            )
        elif spec.get("g537_frequency"):
            print(
                f"Shared prefix, independent 4096-token branches: {sorted({t['injections'] for t in sequence})}, "
                f"background={sorted({t['background'] for t in sequence})}, "
                f"total appends={sum(t['injections'] for t in sequence)}"
            )
        elif spec.get("g535_smoke"):
            print("Smoke: 4 warm-up, 6 timing, 1 audit and 1 drain trial on one owner with 4 streams")
        else:
            print("Full: 16 warm-up, 144 timing, 24 audit and 1 drain trial with 4/16 streams")
    elif spec.get("g534_control"):
        print("G5.34 local, prepared local and PCP4, 4/16 streams: 16 warm-up, 144 timing, 24 audit and 1 drain trial")
    elif spec.get("g532_confirm"):
        print("G5.32 fixed 3072 cutoff, 4/16 streams: 48 warm-up, 384 timing, 96 audit and 1 drain trial")
    elif spec.get("g531_trigger"):
        print("G5.31 single-step PCP4 vs local, 4/8/16 streams: 54 warm-up, 432 timing, 108 audit and 1 drain trial")
    elif a.g520:
        print("G5.20 original projections, 4/16 streams: 24 warm-up, 192 timing, 48 audit and 3 drain trials")
    if a.g518:
        print("G5.18 AllGather projections: 20 warm-up, 144 timing, 48 audit and 3 drain trials")
    if a.g517:
        print("G5.17 KV AllGather: 16 warm-up, 144 timing, 24 audit and 3 drain trials")
    if a.g516:
        print("G5.16 repeated layer timing: 12 warm-up, 96 timing, 24 audit and 3 drain trials")
    if a.g515:
        print("G5.15 layer exchange: 20 warm-up, 96 timing, 24 audit and 3 drain trials")
    if a.g514:
        print("G5.14 prefix packing: 20 warm-up, 96 timing, 24 audit and 3 drain trials")
    if a.g513:
        print("G5.13 repeated pairs: 12 warm-up, 96 timing, 24 audit and 3 drain trials")
    if a.g512:
        print("G5.12 KV readback control: 12 warm-up, 72 measured and 3 drain trials")
    if a.g511:
        print("G5.11 full KV readback: 12 warm-up, 72 measured and 3 drain trials")
    if a.g510:
        print("G5.10 fixed HCCL groups: 12 warm-up, 72 measured and 3 drain trials")
    if a.g59:
        print("G5.9 retrieval: 20 warm-up and 100 measured trials, no tensor captures")
    if a.g58:
        print("G5.8 live PCP with unpadded Triton and n6144 gate variants (mixed forward only)")
    if a.g57:
        print(f"G5.7 single-decoder replay out,gate split_k={not a.no_split_k} (no live PCP)")
    if a.g56:
        print(f"G5.6 single-decoder replay K={a.tile_k} (no live PCP)")
    if a.g55:
        print(f"G5.5 linear backend={a.linear_backend} (mixed forward only)")
    if a.dry_run:
        for name, (cmd, device, _) in commands.items():
            print(f"{name} device={device} {shlex.join(cmd)}")
        return 0

    launch_g1.create_output(a)
    save(a.out / "plan.json", spec)
    save(a.out / "commands.json", commands)
    processes, stage = {}, "preflight"
    try:
        launch_g1.preflight(a)
        if retrieval:
            from g59_inputs import for_run

            stage = "retrieval_preflight"
            if spec.get("g537_frequency"):
                from g537_client import prompts

                for seed, k in sorted({(t["seed"], t["injections"]) for t in sequence}):
                    prompts(spec, seed, k)
            else:
                for trial in sequence:
                    if trial["arm"] == "native" or trial.get("variant") == "drain":
                        for_run(spec, trial["seed"], trial["suffix"])
        if a.g55 or a.g56 or a.g57 or a.g58 or retrieval:
            stage = "linear_preflight"
            with (a.out / "linear_preflight.log").open("wb") as log:
                command = [
                    sys.executable,
                    str(launch_g1.HERE / "g55_check.py"),
                    "--model",
                    str(a.model),
                    "--linear-backend",
                    a.linear_backend,
                ]
                if a.g56:
                    command.extend(["--tile-k", *map(str, a.tile_k)])
                if a.g57:
                    command.append("--g57")
                    if a.no_split_k:
                        command.append("--no-split-k")
                if (
                    a.g58
                    or a.g59
                    or a.g510
                    or a.g511
                    or a.g512
                    or a.g513
                    or a.g514
                    or a.g515
                    or a.g516
                    or a.g517
                    or a.g518
                ):
                    command.append("--g58")
                if a.g517 or a.g518 or a.g520 or fixed_width(spec):
                    command.append("--check-all-gather")
                check = subprocess.run(
                    command,
                    cwd=a.out,
                    env=run.environment(a.d_device),
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    timeout=a.startup_timeout,
                )
                if check.returncode:
                    raise RuntimeError(f"{label} {a.linear_backend} check failed. See {a.out}/linear_preflight.log")
        stage = "ports"
        for port in ports(a, sequence):
            with socket.socket() as sock:
                sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                sock.bind(("0.0.0.0", port))
        for name, (cmd, device, url) in commands.items():
            stage = f"startup/{name}"
            cwd = a.out
            env = run.environment(device)
            if name.startswith("d"):
                cwd = a.out / name
                cwd.mkdir()
                if spec.get("g536_low_memory"):
                    env["HCCL_BUFFSIZE"] = str(a.g536_memory["hccl_mb"])
                env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(launch_g1.HERE), env.get("PYTHONPATH")]))
            with (a.out / f"{name}.log").open("wb") as log:
                processes[name] = subprocess.Popen(
                    cmd, cwd=cwd, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True
                )
            save(a.out / "pids.json", {k: v.pid for k, v in processes.items()})
            run.wait_ready(processes, name, url, a.startup_timeout, a.out)
        stage = "matrix"
        summary = run_matrix(a, sequence, pool)
    except (Exception, SystemExit, KeyboardInterrupt) as exc:
        current = a.out / "current.json"
        report = dict(status=f"{label}_FAIL", stage=stage, error_type=type(exc).__name__)
        if current.exists():
            marker = json.loads(current.read_text())
            if a.g52:
                report["wave"] = marker["wave"]
                report["participants"] = [
                    dict(
                        **t,
                        joined=[p.stem for p in sorted(trial_dir(a.out, t).glob("join-*.json"))],
                        ready=(trial_dir(a.out, t) / "g52-ready.json").is_file(),
                    )
                    for t in g52_plan.waves(spec)[marker["wave"]]
                ]
            else:
                trial = sequence[marker["index"]]
                folder = trial_dir(a.out, trial)
                if trial.get("prepare_only"):
                    folder = folder / "prepare"
                report.update(current=trial, joined=[p.stem for p in sorted(folder.glob("join-*.json"))])
        save(a.out / "summary.json", report)
        # HTTP errors can include request data. Keep the detailed diagnostic on the experiment host.
        save(a.out / "failure.json", dict(**report, error=str(exc)))
        raise
    finally:
        run.shutdown(processes)
    if chunk_stage(vars(a)) or getattr(a, "g536_graph", False):
        return 0
    save(a.out / "summary.json", summary, compact=a.g516 or a.g517 or a.g518 or a.g520 or fixed_width(spec))
    if a.g520 or fixed_width(spec):
        from g518_results import result_files

        for path in result_files(a.out, stage=label.lower()):
            print(path)
    print(summary["status"], a.out / "summary.json")
    return 0 if summary["status"] == f"{label}_PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
