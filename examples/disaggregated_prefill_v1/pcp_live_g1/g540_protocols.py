# SPDX-License-Identifier: Apache-2.0
"""Compare fixed and conversational follow-ups from two reviewed G5.40 runs."""

from g1_verify import require
from g5_sweeps import CONTROL_SEED


def _cases(report, fixed):
    rows = {case["seed"]: case for case in report["cases"]}
    require(
        report["status"] == "G540_REVIEW"
        and report["trials"] == 34
        and report.get("fixed_reuse", False) is fixed
        and not report.get("answer_reuse")
        and (report["owner_loads"], report["helper_loads"], report["lengths"]) == ([24], [4], [4096])
        and len(report["cases"]) == 6
        and sorted(rows) == list(range(CONTROL_SEED + 1, CONTROL_SEED + 7)),
        "Expected six G5.40 seeds at owner 24, helper 4 and 4096 tokens for each follow-up protocol",
    )
    return rows


def _strict(report):
    cell = report["by_background"]["24"]["by_helper_load"]["4"]["by_length"]["4096"]
    score = cell["paired_scores"]["reuse"]
    return {k: score[k] for k in ("n", "excluded", "both_correct", "both_wrong", "lost", "gained")}


def _scores(arms):
    # Only the actual follow-up input can leak. Fixed mode replaces the emitted reply.
    eligible = [a["correct"]["reuse"] for a in arms if not a["reuse_leaked"]]
    return dict(n=len(eligible), correct=sum(eligible), leaked=len(arms) - len(eligible))


def _contrast(pairs):
    shared = [
        (a["correct"]["reuse"], b["correct"]["reuse"])
        for a, b in pairs
        if not a["reuse_leaked"] and not b["reuse_leaked"]
    ]
    return dict(
        fixed=_scores([a for a, _ in pairs]),
        conversation=_scores([b for _, b in pairs]),
        intersection=dict(
            n=len(shared),
            both_correct=shared.count((True, True)),
            both_wrong=shared.count((False, False)),
            fixed_only_correct=shared.count((True, False)),
            conversation_only_correct=shared.count((False, True)),
        ),
    )


def compare(fixed, conversation):
    """Match timed slots after g540_stats.review. Only strict_pairs measures same-input B1 vs PCP4."""
    left, right = _cases(fixed, True), _cases(conversation, False)
    require(all(fixed[k] == conversation[k] for k in ("devices", "checkpoint")), "G5.40 deployment changed")
    modes = {}
    for mode, prefix in (("B1", "native"), ("PCP4", "pcp")):
        pairs = []
        for seed in sorted(left):
            for repeat in (1, 2):
                slot = f"{prefix}{repeat}"
                a, b = (rows[seed]["arms"][slot] for rows in (left, right))
                require(
                    a["append_prompt_sha256"] and a["append_prompt_sha256"] == b["append_prompt_sha256"],
                    f"Append input mismatch at seed {seed}, {slot}",
                )
                require(
                    a["readback"]["reuse_hit"] == b["readback"]["reuse_hit"] == 12288,
                    f"Incomplete reuse hit at seed {seed}, {slot}",
                )
                pairs.append((a, b))
        modes[mode] = _contrast(pairs)
    strict = dict(fixed=_strict(fixed), conversation=_strict(conversation))
    return dict(seeds=sorted(left), by_mode=modes, strict_pairs=strict)
