# SPDX-License-Identifier: Apache-2.0
"""Repeated independent branches of one hot 8192-token prefix on a fixed PCP4 group."""

from g1_verify import require
from g5_sweeps import CONTROL_LENGTHS, CONTROL_RULES, CONTROL_SEED
from g59_plan import check_retrieval, retrieval_trial
from g513_plan import ABBA, BAAB
from g520_plan import LOADS, WARMUP, projection_settings
from g523_plan import OWNERS

BG_INPUT = 128
BG_OUTPUT = 256
APPEND_OUTPUT = 20
COUNTS = (1, 2, 4, 8)


def milestones(k):
    require(type(k) is int and k in COUNTS, "Expected 1, 2, 4 or 8 appends")
    # At K=8 the last send targets token 214. Allow 22 steps of skew
    # after its 20 outputs before the earliest background stream ends.
    return tuple(32 + i * 26 * (8 // k) for i in range(k))


def sequence(spec):
    # Same aggregate KV budget as G5.36, with a longer observation window.
    check_retrieval(spec, "g520", rules=CONTROL_RULES, lengths=CONTROL_LENGTHS, bg_output=BG_OUTPUT)
    smoke = spec.get("g535_smoke", False)
    require(
        all(
            spec.get(k) is True
            for k in ("g537_frequency", "g536_graph", "g536_low_memory", "g535_moe", "g534_control", "g531_trigger")
        )
        and spec["g536_mode"] == "graph"
        and not spec.get("graph_first")
        and spec["bg_output"] == BG_OUTPUT
        and type(smoke) is bool
        and spec["budget"] == 8192
        and spec["seed"] == CONTROL_SEED,
        "G5.37 needs graph-only low-memory PCP4 with the 256-output frequency matrix",
    )
    jobs = []

    def add(case, load, k, iteration, slot):
        native = slot.startswith("native")
        audit = slot in ("audit", "drain")
        row = retrieval_trial(spec, len(jobs), case, iteration, "native" if native else "split")
        row.update(
            # Reserve eight distinct branch seeds and rotate the first
            # lookup across all four PCP shards (warehouse uses seed % 4).
            seed=spec["seed"] + iteration * 9,
            background=load,
            injections=k,
            g531_trigger=True,
            g534_control=True,
            g535_moe=True,
            g536_low_memory=True,
            slot=slot,
            prepare_only=False,
            variant="native" if native else "drain" if slot == "drain" else "resident",
            check="drain" if slot == "drain" else "batched" if audit else "native" if native else "no_readback",
            prefix_method="native" if native else "packed",
            prefix_audit=audit,
        )
        row.update(projection_settings(row))
        jobs.append(row)

    owners, loads, counts = (OWNERS[:1], LOADS[:1], (1, 8)) if smoke else (OWNERS, LOADS, COUNTS)
    for case in owners:
        for load in loads:
            for slot in WARMUP:
                add(case, load, 1, 0, slot)
    for i in range(1, 2 if smoke else 7):
        for case in owners if i % 2 else owners[::-1]:
            j = i + OWNERS.index(case)
            for load in loads if j % 2 else loads[::-1]:
                shift = (j - 1 + LOADS.index(load)) % len(counts)
                for k in counts[shift:] + counts[:shift]:
                    for slot in ABBA if (j + LOADS.index(load) + COUNTS.index(k)) % 2 else BAAB:
                        add(case, load, k, i, slot)
                    # Independent CPU readback trial per owner, concurrency and frequency.
                    if i == 1:
                        add(case, load, k, i, "audit")
    add(owners[0], loads[0], 1, 7, "drain")
    return jobs
