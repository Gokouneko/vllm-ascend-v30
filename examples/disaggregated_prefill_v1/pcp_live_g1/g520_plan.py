# SPDX-License-Identifier: Apache-2.0
"""Interleave two owner decode loads on one fixed, resident AllGather pool."""

from g1_verify import require
from g5_plan import topology
from g5_sweeps import G540_OWNER_LOADS, MOE_LENGTHS, TRIGGER_LOADS
from g58_plan import CASES
from g59_plan import check_retrieval, retrieval_trial
from g513_plan import ABBA, BAAB

LOADS = (4, 16)
WARMUP = ("native1", "audit", "pcp1")


def projection_settings(trial):
    slot = trial["slot"]
    prepare = slot in ("warm1", "warm2")
    allowed = G540_OWNER_LOADS if trial.get("g540_load") and trial.get("g538_sweep") else LOADS
    if prepare or "prepare_only" in trial or trial.get("g534_control"):
        require(
            trial.get("g534_control") is True
            and trial.get("g531_trigger") is True
            and trial.get("prepare_only") is prepare
            and (
                (not prepare and trial.get("g535_moe") is True and trial["suffix"] in MOE_LENGTHS)
                if trial.get("g538_sweep") is True
                else trial["suffix"] == 4096
            )
            and trial["background"] in allowed
            and (not prepare or trial["variant"] == trial["check"] == trial["prefix_method"] == "native"),
            "G5.34 preparation-only control requires a matching local slot and load",
        )
    local = prepare or slot in ("native1", "native2")
    require(
        (local or slot in ("pcp1", "pcp2", "audit", "drain"))
        and type(trial["background"]) is int
        and trial["background"]
        in (TRIGGER_LOADS if trial.get("g531_trigger") and not trial.get("g540_load") else allowed)
        and trial["arm"] == ("native" if local else "split")
        and trial["mode"] == ("B1" if local else "C")
        and trial["operators"] == []
        and trial["gate_impl"] == "original"
        and trial["pad_projections"] is False
        and trial["projections"] == []
        and trial["prefix_audit"] is (slot in ("audit", "drain")),
        "G5.20 requires the default projections and a scheduled decode load",
    )
    return dict(poll_ms=0 if local else 1, hot_method="native" if local else "gather")


def sequence(spec):
    check_retrieval(spec, "g520")
    pool = topology(spec)
    result, groups = [], {}

    def add(case, iteration, background, slot):
        native = slot.startswith("native")
        audit = slot in ("audit", "drain")
        trial = retrieval_trial(spec, len(result), case, iteration, "native" if native else "split")
        trial.update(
            background=background,
            slot=slot,
            variant="native" if native else "drain" if slot == "drain" else "resident",
            check=("drain" if slot == "drain" else "batched") if audit else "native" if native else "no_readback",
            prefix_method="native" if native else "packed",
            prefix_audit=audit,
        )
        trial.update(projection_settings(trial))
        result.append(trial)
        if trial["variant"] == "resident":
            groups.setdefault(pool.route(trial["owner"], trial["suffix"]).members, case)

    for background in LOADS:
        for case in range(len(CASES)):
            for slot in WARMUP:
                add(case, 0, background, slot)
    for iteration in range(1, 7):
        for case in range(len(CASES)):
            # Reverse the load order halfway through. For each load, each owner runs
            # three mirrored blocks in each direction. The two owners start oppositely.
            reverse = ((iteration > 3) + case // 2) % 2
            for background in LOADS[::-1] if reverse else LOADS:
                order = ABBA if (iteration + case // 2 + LOADS.index(background)) % 2 else BAAB
                for slot in (*order, "audit"):
                    add(case, iteration, background, slot)
    for case in groups.values():
        add(case, 7, LOADS[0], "drain")
    return result
