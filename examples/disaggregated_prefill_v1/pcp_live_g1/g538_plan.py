# SPDX-License-Identifier: Apache-2.0
"""One graph deployment, matched native/PCP4 appends at up to five lengths."""

from g1_verify import require
from g5_sweeps import CONTROL_SEED, MOE_LENGTHS, decoder_budget
from g59_plan import check_retrieval, retrieval_trial
from g513_plan import ABBA, BAAB
from g520_plan import WARMUP, projection_settings
from g523_plan import OWNERS
from g535_model import MAX_LEN
from g536_config import decode_loads, four_streams_only


def rules(lengths):
    require(
        isinstance(lengths, list)
        and lengths
        and all(type(n) is int and n in MOE_LENGTHS for n in lengths)
        and lengths == sorted(set(lengths)),
        f"G5.38 needs a nonempty increasing subset of {MOE_LENGTHS}",
    )
    return ",".join(f"{length}:4" for length in lengths)


def model_len(lengths):
    # Final prompt hits the entire append, schedules 128 more positions
    # and generates 32 tokens. Reserve two complete 128-token blocks.
    return max(MAX_LEN, 8192 + max(lengths) + 256)


def sequence(spec, *, seed_base=CONTROL_SEED, reverse_arms=False):
    lengths = spec["lengths"]
    check_retrieval(spec, "g520", rules=rules(lengths), lengths=lengths)
    smoke = spec.get("g535_smoke", False)
    four_streams = spec.get("g538_four_streams", False)
    single_owner = spec.get("g538_single_owner", False)
    require(
        all(type(flag) is bool for flag in (smoke, four_streams, single_owner))
        and sum((smoke, four_streams, single_owner)) <= 1
        and not (spec.get("g539_chunked") and (four_streams or single_owner))
        and not (spec.get("g539_four_streams") and not spec.get("g539_chunked")),
        "Conflicting G5.38/39 owner and background settings",
    )
    require(
        all(
            spec.get(key) is True
            for key in ("g538_sweep", "g536_graph", "g536_low_memory", "g535_moe", "g534_control", "g531_trigger")
        )
        and not any(spec.get(k) for k in ("g532_confirm", "g537_frequency", "graph_first"))
        and (spec["g536_mode"] == "graph" or (spec.get("g539_chunked") and spec["g536_mode"] == "eager"))
        and type(spec["budget"]) is int
        and spec["budget"]
        == decoder_budget(
            lengths,
            spec.get("owner_loads") if spec.get("g540_load") else None,
            match_3h=spec.get("g540_match_3h", False),
        )
        and spec["seed"] == seed_base,
        "G5.38 needs graph-only low-memory PCP4 and matched inputs with a complete single-step budget",
    )
    jobs = []
    only_four = four_streams_only(spec)
    owners = OWNERS[:1] if only_four or single_owner else OWNERS
    loads = decode_loads(only_four, spec.get("owner_loads") if spec.get("g540_load") else None)

    def add(case, iteration, length, load, slot):
        native = slot.startswith("native")
        audit = slot in ("audit", "drain")
        row = retrieval_trial(spec, len(jobs), case, iteration, "native" if native else "split")
        row.update(
            suffix=length,
            background=load,
            seed=spec["seed"] + iteration,
            g531_trigger=True,
            g534_control=True,
            g535_moe=True,
            g536_low_memory=True,
            g538_sweep=True,
            slot=slot,
            prepare_only=False,
            variant="native" if native else "drain" if slot == "drain" else "resident",
            check="drain" if slot == "drain" else "batched" if audit else "native" if native else "no_readback",
            prefix_method="native" if native else "packed",
            prefix_audit=audit,
        )
        if spec.get("g540_load") and "owner_loads" in spec:
            row["g540_load"] = True
        row.update(projection_settings(row))
        jobs.append(row)

    # Test the largest allocation on every initiator before collecting timings.
    for length in reversed(lengths):
        for load in reversed(loads):
            for case in owners:
                for slot in WARMUP:
                    add(case, 0, length, load, slot)

    for i in range(1, 2 if smoke else 7):
        for case in owners if i % 2 else owners[::-1]:
            owner = owners.index(case)
            # Rotate lengths and mirror on the other owner to limit order bias.
            shift = (i - 1) % len(lengths)
            order = lengths[shift:] + lengths[:shift]
            for length in order if not owner else order[::-1]:
                j = owner + lengths.index(length)
                for load in loads if (j + (i > 3)) % 2 == 0 else loads[::-1]:
                    slots = ABBA if (i + j + loads.index(load) + reverse_arms) % 2 else BAAB
                    for slot in (*slots, "audit"):
                        add(case, i, length, load, slot)
    add(owners[0], 7, lengths[0], loads[0], "drain")
    return jobs
