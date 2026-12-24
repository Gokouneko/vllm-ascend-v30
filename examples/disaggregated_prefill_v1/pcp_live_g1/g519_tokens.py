# SPDX-License-Identifier: Apache-2.0
"""Classify output differences between two verified G5.18 trials without exporting generated content."""

from itertools import groupby

from g1_verify import require

STOPS = ("<|im_end|>", "<|endoftext|>")


def _number(tokenizer, ids):
    # Match g59_inputs.score even if an EOS spelling was generated as multiple ordinary tokens.
    text = tokenizer.decode(ids, skip_special_tokens=False)
    for stop in STOPS:
        text = text.partition(stop)[0]
    return next(("".join(chars) for numeric, chars in groupby(text, str.isdecimal) if numeric), "")


def _visible(ids, stops, first):
    for i in range(len(ids)):
        if any(ids[i : i + len(stop)] == stop for stop in stops):
            return ids[:i], "before" if first < i else "at" if first == i else "after"
    return ids, "none"


def _target(left, right, first, tokenizer, answer, eligible):
    require(isinstance(answer, str) and len(answer) == 6 and answer.isascii() and answer.isdecimal(), "Bad answer")
    stops = [tokenizer.encode(marker, add_special_tokens=False).ids for marker in STOPS]
    require(all(stops), "Missing end marker")
    x, left_eos = _visible(left, stops, first)
    y, right_eos = _visible(right, stops, first)
    a, b = _number(tokenizer, x), _number(tokenizer, y)
    # A common prefix of six digits can still grow to seven. Require the entire first number on both sides.
    complete = len(a) == 6 and a == b == _number(tokenizer, x[:first])
    if a == answer:
        quality = "both_correct" if b == answer else "lost"
    else:
        quality = "gained" if b == answer else "both_wrong"
    return dict(
        visible_equal=x == y,
        left_eos=left_eos,
        right_eos=right_eos,
        answer_complete=complete,
        eligible=eligible,
        quality=quality if eligible else "excluded",
    )


def compare(turns_left, turns_right, comparison, tokenizer, answers):
    """Count changed output positions, including forced tails. All positions are zero-based.

    Comparable means matching inputs. The retrieval verdict additionally excludes leaked reuse
    answers. Each EOS label describes the first difference relative to that side's first stop.
    """
    left, right = turns_left, turns_right
    require(len(left["bg"]) == len(right["bg"]), "Unpaired backgrounds")
    require(left["prime"]["output_ids"] == right["prime"]["output_ids"], "Different prime outputs")
    matched = left["prime"]["prompt_ids"] == right["prime"]["prompt_ids"] and all(
        x["prompt_ids"] == y["prompt_ids"] for x, y in zip(left["bg"], right["bg"])
    )
    changes, expected = [], []
    backgrounds = iter(comparison["background_changes"])
    for turn in ("append", "reuse", "bg"):
        rows = zip(left["bg"], right["bg"]) if turn == "bg" else [(left[turn], right[turn])]
        for index, (x, y) in enumerate(rows):
            a, b = x["output_ids"], y["output_ids"]
            require(len(a) == len(b), "Mismatched fixed output lengths")
            comparable = x["prompt_ids"] == y["prompt_ids"]
            if turn != "bg":
                comparable = matched and comparable
                require(comparison["same_inputs"][turn] is comparable, "Inconsistent recorded input comparison")
            diffs = [i for i, (u, v) in enumerate(zip(a, b)) if u != v]
            if not diffs:
                continue
            first = diffs[0]
            expected.append(dict(turn=turn, index=index, position=first))
            row = dict(turn=turn, index=index, first=first, different=len(diffs), comparable=comparable)
            if turn == "bg":
                event = next(backgrounds, None)
                require(
                    event is not None
                    and event["stream"] == index
                    and event["first"] == first
                    and event["relation"] in ("before", "at", "after", "ambiguous"),
                    "Inconsistent background difference",
                )
                row["relation"] = event["relation"]
            else:
                eligible = comparison["eligible"][turn]
                require(type(eligible) is bool and (comparable or not eligible), "Inconsistent score eligibility")
                row.update(_target(a, b, first, tokenizer, answers[turn], eligible))
            changes.append(row)
    require(
        comparison["first_changes"] == expected
        and comparison["same_outputs"] is (not changes)
        and next(backgrounds, None) is None,
        "Output differences disagree with the verified summary",
    )
    return dict(changes=changes)
