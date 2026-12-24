# SPDX-License-Identifier: Apache-2.0
"""Balance four prefix paths within each length and audit each input independently."""

from g5_plan import topology
from g58_plan import CASES
from g59_plan import check_retrieval, retrieval_trial

TIMED = ("native", "indexed", "spans", "packed")
SLOTS = (*TIMED, "audit")


def sequence(spec):
    check_retrieval(spec, "g514")
    pool = topology(spec)
    result, groups = [], {}

    def add(case, iteration, slot):
        native = slot == "native"
        audit = slot in ("audit", "drain")
        trial = retrieval_trial(spec, len(result), case, iteration, "native" if native else "n6144")
        trial.update(
            slot=slot,
            variant="native" if native else "drain" if slot == "drain" else "resident",
            check=("drain" if slot == "drain" else "batched") if audit else "native" if native else "no_readback",
            prefix_audit=audit,
            prefix_method="packed" if audit else slot,
        )
        result.append(trial)
        if trial["variant"] == "resident":
            groups.setdefault(pool.route(trial["owner"], trial["suffix"]).members, case)

    for case in range(len(CASES)):
        # Validate both span layouts before their first timed run.
        for slot in ("native", "indexed", "audit", "spans", "packed"):
            add(case, 0, slot)
    for iteration in range(1, 7):
        for case in range(len(CASES)):
            # Each length has 12 inputs. Each position and ordered neighbour occurs three times.
            start = iteration - 1 + 2 * (case // 2)
            for offset in (0, 1, -1, 2):
                add(case, iteration, TIMED[(start + offset) % 4])
            add(case, iteration, "audit")
    for case in groups.values():
        add(case, 7, "drain")
    return result
