# SPDX-License-Identifier: Apache-2.0
"""Build a fixed-length warehouse log and query two records in different append shards."""

from __future__ import annotations

import random
from functools import lru_cache
from itertools import groupby
from pathlib import Path

from g1_verify import require
from g5_sweeps import CONFIRM_LENGTHS, LENGTHS, MOE_LENGTHS, SWEEP_LENGTHS

SHARD = 1024


@lru_cache(maxsize=2)
def _tokenizer(model):
    # The offline experiment uses the exact tokenizer installed alongside the model.
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(str(Path(model) / "tokenizer.json"))
    tokenizer.no_padding()
    tokenizer.no_truncation()
    return tokenizer


def build(model, seed, suffix):
    """Return only the new IDs for each turn. The client prepends actual conversation history."""
    require(type(seed) is int and seed > 0, "G5.9 needs a positive integer seed")
    require(type(suffix) is int and suffix in (2048, 4096), "G5.9 needs 2048 or 4096 new tokens")
    return warehouse(model, seed, suffix, SHARD)


def for_run(spec, seed, suffix):
    """Use identical prime text, questions and answers across matched length sweeps."""
    lengths = next((v for k, v in SWEEP_LENGTHS.items() if spec.get(k)), None)
    if spec.get("g538_sweep"):
        lengths = MOE_LENGTHS
    elif spec.get("g531_trigger"):
        lengths = CONFIRM_LENGTHS if spec.get("g532_confirm") else LENGTHS
    if lengths is not None:
        require(type(suffix) is int and suffix in lengths, "Unexpected length sweep input")
        # Start from the G5.21 4096-token RNG state, including the same four record buckets.
        task = warehouse(spec["model"], seed, suffix, suffix // 4, rng_suffix=4096)
        if spec.get("fixed_reuse") or spec.get("answer_reuse"):
            require(
                spec.get("g540_load") is True and not (spec.get("fixed_reuse") and spec.get("answer_reuse")),
                "Expected one G5.40 reuse control",
            )
            # Keep the original 96-token question. Replace just the generated reply
            # to measure retrieval from the same complete cached blocks in both arms.
            separator = _tokenizer(spec["model"]).encode("-", add_special_tokens=False).ids
            require(len(separator) == 1, "Expected a single log separator")
            task["reuse_bridge"] = separator * 32
            if spec.get("answer_reuse"):
                task["answer_reuse"] = True
        return task
    return build(spec["model"], seed, suffix)


def reuse_reply(model, task, output_ids):
    """Keep only the first generated answer, never a reference answer or a guessed continuation."""
    if not task.get("answer_reuse"):
        return task.get("reuse_bridge", output_ids)
    from g519_tokens import _number

    tokenizer = _tokenizer(model)
    number = _number(tokenizer, output_ids)
    padding = task["reuse_bridge"]
    if len(number) != 6 or not number.isascii():
        # Preserve the failed append score and the original 32-token control. Never fill in the answer.
        return padding
    reply = tokenizer.encode(f" {number}.\n", add_special_tokens=False).ids
    require(0 < len(reply) <= len(padding) == 32, "Invalid G5.40 answer length")
    return reply + padding[len(reply) :]


def warehouse(model, seed, suffix, bucket, *, rng_suffix=None):
    """Place records in opposite halves, centered in buckets of the chosen size."""
    require(type(seed) is int and seed > 0, "Expected a positive seed")
    require(type(bucket) is int and bucket > 0 and bucket % 2 == 0, "Expected an even bucket size")
    require(type(suffix) is int and suffix >= 2 * bucket and suffix % bucket == 0, "Incomplete record buckets")
    tokenizer = _tokenizer(model)
    rng = random.Random(f"g59-warehouse-{seed}-{rng_suffix or suffix}")
    width = suffix // bucket
    shards = {"append": seed % width, "reuse": (seed + width // 2) % width}
    names = rng.sample(("Orchid", "Falcon", "Maple", "Harbor", "Sunset", "Summit"), 2)
    parcels = dict(zip(shards, names))
    answers = dict(zip(shards, map(str, rng.sample(range(100000, 1000000), 2))))

    def encode(text):
        return tokenizer.encode(text, add_special_tokens=False).ids

    separator = encode("-")
    require(len(separator) == 1, "Expected a single token for the log separator")

    def log(size):
        # Use complete log lines. A short horizontal separator fills the last partial line.
        require(size >= 0, "Warehouse text exceeds the G5.9 prompt budget")
        ids = []
        while len(ids) < size:
            bay = rng.randrange(1, 100)
            count = rng.randrange(1, 500)
            item = rng.choice(("bolts", "brackets", "hinges", "pipes", "pumps", "rollers", "valves", "washers"))
            action = rng.choice(("received", "inspected", "packed", "shipped", "sorted"))
            line = encode(f"Bay {bay} {action} {count} boxes of {item}.\n")
            require(line, "Empty G5.9 log encoding")
            if len(ids) + len(line) > size:
                ids.extend(separator * (size - len(ids)))
                break
            ids.extend(line)
        return ids

    def question(turn):
        return encode(f"\n\nLook up the log. Give only six digits.\nThe pickup code for parcel {parcels[turn]} is")

    start = encode("Warehouse inventory log\n")
    end = encode("\nNext inventory entry\nBay")
    prime = start + log(8161 - len(start) - len(end)) + end
    append = encode("\n\nDispatch log and parcel pickup records\n")
    for turn, shard in sorted(shards.items(), key=lambda pair: pair[1]):
        # Position zero of the scheduled append is the last token generated by the prime.
        offset = shard * bucket + bucket // 2 - 1
        record = encode(f"\nThe pickup code for parcel {parcels[turn]} is {answers[turn]}.\n")
        require(0 < len(record) < bucket // 2, "G5.9 record would cross a shard boundary")
        append.extend(log(offset - len(append)))
        append.extend(record)
    query = question("append")
    append.extend(log(suffix - 1 - len(append) - len(query)))
    append.extend(query)
    boundary, follow = encode("\n\n"), question("reuse")
    reuse = boundary + log(96 - len(boundary) - len(follow)) + follow
    return dict(prime=prime, append=append, reuse=reuse, answers=answers, shards=shards)


def _decode(model, output_ids, answer):
    require(
        isinstance(answer, str) and len(answer) == 6 and answer.isascii() and answer.isdecimal(),
        "Expected a six-digit warehouse pickup code",
    )
    return _tokenizer(model).decode(list(output_ids), skip_special_tokens=False)


def score(model, output_ids, answer):
    """Match the first full digit sequence before EOS. Ignore guesses in the forced continuation."""
    text = _decode(model, output_ids, answer)
    for stop in ("<|im_end|>", "<|endoftext|>"):
        text = text.partition(stop)[0]
    for numeric, chars in groupby(text, str.isdecimal):
        if numeric:
            return "".join(chars) == answer
    return False


def contains_answer(model, output_ids, answer):
    """Any occurrence is a possible leak, since reuse sees even the output generated after EOS."""
    return answer in _decode(model, output_ids, answer)
