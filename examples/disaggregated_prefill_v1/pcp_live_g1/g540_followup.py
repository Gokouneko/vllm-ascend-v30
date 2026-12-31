# SPDX-License-Identifier: Apache-2.0
"""Classify controlled G5.40 follow-ups without exporting text or token IDs."""

import argparse
import json
from collections import Counter
from pathlib import Path

import g5_verify
import g59_inputs
from g1_verify import digest, require
from g5_plan import trial_dir, trials
from g519_tokens import _number


def classify(number, answers):
    if not number:
        return "no_number_before_eos"
    if number == answers["reuse"]:
        return "correct"
    if number == answers["append"]:
        return "previous_answer"
    return "other_six_digits" if len(number) == 6 else "wrong_length"


def inspect(root):
    graph = root / "graph"
    plan = json.loads((graph / "plan.json").read_bytes())
    report = json.loads((root / "summary.json").read_bytes())
    require(
        plan.get("g540_load")
        and (plan.get("fixed_reuse") or plan.get("answer_reuse"))
        and all(plan.get(k, False) is report.get(k, False) for k in ("fixed_reuse", "answer_reuse"))
        and report["status"] in ("G540_SMOKE_REVIEW", "G540_REVIEW"),
        "Expected a completed G5.40 controlled follow-up run",
    )
    jobs = trials(plan)
    tokenizer = g59_inputs._tokenizer(plan["model"])
    result = []
    for case in report["cases"]:
        task = g59_inputs.for_run(plan, case["seed"], case["suffix"])
        counts = {"B1": Counter(), "PCP4": Counter()}
        for mode, slots in (("B1", ("native1", "native2")), ("PCP4", ("pcp1", "pcp2"))):
            for slot in slots:
                arm = case["arms"][slot]
                job = jobs[arm["index"]]
                require(
                    job["mode"] == ("B1" if mode == "B1" else "C")
                    and all(job[key] == case[key] for key in ("seed", "background", "suffix", "helper_load")),
                    "Trial does not match the summary",
                )
                _, _, turns = g5_verify.read_client(trial_dir(graph, job), plan, job)
                prompt = turns["reuse"]["prompt_ids"]
                reply = g59_inputs.reuse_reply(plan["model"], task, turns["append"]["output_ids"])
                require(
                    digest(prompt) == arm["reuse_prompt_sha256"] and prompt[-128:] == reply + task["reuse"],
                    "Check the experiment tokenizer and the follow-up prompt",
                )
                number = _number(tokenizer, turns["reuse"]["output_ids"])
                category = classify(number, task["answers"])
                require((category == "correct") == arm["correct"]["reuse"], "Follow-up score disagrees with summary")
                counts[mode][category] += 1
        result.append(
            dict(
                seed=case["seed"],
                owner_load=case["background"],
                per_helper=case["helper_load"],
                tokens=case["suffix"],
                **counts,
            )
        )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="G5.40 OUT directory with graph/ and summary.json")
    print(json.dumps(inspect(parser.parse_args().root), indent=2))
