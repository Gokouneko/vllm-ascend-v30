# SPDX-License-Identifier: Apache-2.0
"""Build matched Qwen3 MoE deployments with graph replay confined to the D workers."""

import json

from g5_sweeps import G540_OWNER_LOADS, owner_sequences
from g535_model import MOE

# A packed prefix broadcast is 64 MiB. Leave room above it, but avoid
# reserving the default 200 MB for each direction of the resident PCP group.
HCCL_MB = 80
BLOCK_BYTES = 128 * MOE.kv_bytes_per_token


def record_owner_capacity(spec):
    # Also sample long single-step appends with a small background batch.
    return owner_sequences(spec.get("owner_loads")) > 24 or (
        spec.get("g540_load") is True and 8192 in spec.get("lengths", ())
    )


def valid_memory_snapshot(mem):
    return (
        isinstance(mem, dict)
        and all(type(mem.get(k)) is int for k in ("free_bytes", "total_bytes", "peak_allocated_bytes"))
        and 0 <= mem["free_bytes"] <= mem["total_bytes"]
        and 0 < mem["peak_allocated_bytes"] <= mem["total_bytes"]
    )


def memory_plan(sequence, hccl_mb):
    """Use actual initiators, including remapped device IDs and the single-owner smoke."""
    if type(hccl_mb) is not int or not 1 <= hccl_mb <= HCCL_MB:
        raise ValueError("Expected a positive HCCL_BUFFSIZE up to 80 MB")
    # Main sequence, one decode block, three per background stream and
    # seven spare. 132 also accommodates the largest reuse on a helper.
    longest = max(t["suffix"] if t.get("g538_sweep") else 4096 for t in sequence)
    if any(t.get("g540_match_3h") for t in sequence):
        longest = max(longest, 4096)
    main_blocks = (8192 + longest) // 128 + 1
    load = max(t["background"] for t in sequence)
    owners = sorted({t["owner"] for t in sequence})
    allowed = G540_OWNER_LOADS if all(t.get("g540_load") for t in sequence) else (4, 16)
    if load not in allowed or not owners:
        raise ValueError("Unexpected G5.36 memory profile")
    return dict(
        owners=owners,
        hccl_mb=hccl_mb,
        owner_blocks=max(132, main_blocks + 3 * load + 7),
        helper_blocks=132,
        block_bytes=BLOCK_BYTES,
        audit_reference="cpu",
    )


def kv_bytes(memory, device):
    role = "owner_blocks" if device in memory["owners"] else "helper_blocks"
    return memory[role] * BLOCK_BYTES


def decoder_mode(mode, memory, device):
    # A card that ever initiates must keep its graphs for the whole deployment.
    return "eager" if memory and device not in memory["owners"] else mode


def four_streams_only(spec):
    """The four-stream sweeps keep the smoke footprint with all six seeds."""
    if spec.get("g535_smoke", False):
        return True
    if spec.get("g539_chunked"):
        return spec.get("g539_four_streams", False)
    return spec.get("g538_sweep") is True and spec.get("g538_four_streams", False)


def decode_loads(four_only, owner_loads=None):
    if owner_loads is None:
        return (4,) if four_only else (4, 16)
    if (
        not isinstance(owner_loads, list)
        or not owner_loads
        or any(type(n) is not int or n not in G540_OWNER_LOADS for n in owner_loads)
        or owner_loads != sorted(set(owner_loads))
    ):
        raise ValueError(f"G5.40 requires an increasing subset of owner loads {G540_OWNER_LOADS}")
    return tuple(owner_loads)


def capture_sizes(four_only, owner_loads=None):
    # The append adds one decode stream to the background batch after the mixed step.
    return [size for load in decode_loads(four_only, owner_loads) for size in (load, load + 1)]


def configure_services(commands, mode, four_only, memory=None, *, frequency=False, owner_loads=None):
    if mode not in ("eager", "graph"):
        raise ValueError("G5.36 requires an eager or graph deployment")
    for name, (cmd, device, _) in commands.items():
        if device is None:
            continue
        if cmd.count("--enforce-eager") != 1 or "--compilation-config" in cmd:
            raise ValueError(f"Unexpected G5.35 graph options on {name}")
        if name == "prefiller":
            continue
        worker = cmd.index("--worker-cls") + 1
        if name != f"d{device}" or cmd[worker] != "g5_worker.G5Worker":
            raise ValueError(f"Unexpected G5.35 decoder on {name}")
        cmd[worker] = "g537_worker.G537Worker" if frequency else "g536_worker.G536Worker"
        if memory:
            option = "--kv-cache-memory-bytes"
            value = str(kv_bytes(memory, device))
            if option in cmd:
                # Offline verification reconstructs the graph side from the
                # archived eager command, which already has the same budget.
                if cmd.count(option) != 1 or cmd[cmd.index(option) + 1] != value:
                    raise ValueError(f"Wrong G5.36 KV capacity on {name}")
            else:
                cmd.extend([option, value])
        if decoder_mode(mode, memory, device) == "graph":
            if owner_sequences(owner_loads) > 24:
                cmd[cmd.index("--max-num-seqs") + 1] = str(owner_sequences(owner_loads))
            configure_decode_graph(cmd, capture_sizes(four_only, owner_loads))


def configure_decode_graph(cmd, sizes):
    """Use the same uncompiled FULL_DECODE_ONLY policy on the standalone decoder."""
    # Keep the dynamic PCP forward outside torch.compile. MRv2 replays
    # pre-captured ACLGraphs only for eligible ordinary decode batches.
    config = dict(
        mode=0,
        cudagraph_mode="FULL_DECODE_ONLY",
        decode_cudagraph_capture_request_sizes=sizes,
        prefill_cudagraph_capture_token_sizes=[],
    )
    pos = cmd.index("--additional-config") + 1
    extra = json.loads(cmd[pos])
    extra.setdefault("ascend_compilation_config", {}).update(
        enable_npugraph_ex=False, enable_static_kernel=False, enable_super_kernel=False
    )
    cmd[pos] = json.dumps(extra)
    cmd.remove("--enforce-eager")
    cmd.extend(["--compilation-config", json.dumps(config)])
