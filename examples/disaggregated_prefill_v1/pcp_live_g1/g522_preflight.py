# SPDX-License-Identifier: Apache-2.0
"""Check a local target model's metadata and retrieval inputs on CPU without loading weights."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import g59_inputs
from g1_verify import require
from g522_target import inspect_model

LENGTHS = (2048, 3072, 4096)
WIDTHS = (2, 4)
SEEDS = range(19886, 19890)
# The last generated prime token is the first scheduled append token.
MAX_CONTEXT = 8192 + max(LENGTHS) + 32 + 96 + 32


def check_inputs(model, vocab_size):
    """Check both records in every planned shard, without recording text or IDs."""
    tokenizer = g59_inputs._tokenizer(model)
    by_length = {}
    for suffix in LENGTHS:
        hits = {str(w): {turn: [0] * w for turn in ("append", "reuse")} for w in WIDTHS}
        for seed in SEEDS:
            task = g59_inputs.warehouse(model, seed, suffix, suffix // 4)
            for key, size in (("prime", 8161), ("append", suffix - 1), ("reuse", 96)):
                ids = task[key]
                require(len(ids) == size, "Wrong input length")
                require(min(ids) >= 0 and max(ids) < vocab_size, "Input token outside the configured vocabulary")
            for width in WIDTHS:
                shard = suffix // width
                # Check the decoded slices. Position 0 belongs to the last prime token.
                parts = [
                    tokenizer.decode(task["append"][max(0, start - 1) : start + shard - 1], skip_special_tokens=False)
                    for start in range(0, suffix, shard)
                ]
                for turn, answer in task["answers"].items():
                    position = task["shards"][turn] * (suffix // 4) + suffix // 8
                    expected = position // shard
                    require(
                        [p.count(answer) for p in parts] == [int(i == expected) for i in range(width)],
                        "Answer not unique in the intended shard",
                    )
                    hits[str(width)][turn][expected] += 1
        require(all(min(counts) > 0 for turns in hits.values() for counts in turns.values()), "Incomplete coverage")
        by_length[str(suffix)] = hits
    return by_length


def check(args):
    info = inspect_model(args.model)
    cfg, text = info["config"], info["text_config"]
    warnings = []
    vocab = text["vocab_size"] or cfg["vocab_size"]
    context = text["max_position_embeddings"] or cfg["max_position_embeddings"]
    target = args.name.lower()
    types = [x["model_type"].lower() for x in (cfg, text) if x["model_type"]]
    family = "deepseek" if target.startswith("deepseek") else "glm"
    if not any(t.startswith(family) for t in types):
        warnings.append("model_family_unconfirmed")
    if not context or context < MAX_CONTEXT:
        warnings.append("check_context_capacity")
    if not args.revision:
        warnings.append("weight_revision_unspecified")
    deployment = {
        key: getattr(args, key) for key in ("tp", "pp", "dp", "ep", "d_cards", "precision", "kv_dtype", "npu")
    }
    if any(x is None for x in deployment.values()):
        warnings.append("deployment_not_fully_specified")
    if args.tp and args.pp and args.dp and args.d_cards and args.tp * args.pp * args.dp > args.d_cards:
        warnings.append("check_decoder_device_count")
    hits = None
    if not vocab:
        warnings.append("missing_vocab_size")
    if not info["tokenizer_files"]["tokenizer.json"]:
        warnings.append("missing_tokenizer_json")
    elif vocab:
        try:
            hits = check_inputs(args.model, vocab)
        except ImportError:
            warnings.append("tokenizers_unavailable")
        except Exception as exc:
            # Tokenizer errors can contain private input strings or filesystem paths.
            warnings.append("check_tokenizer_or_record_placement")
            print("Input check failed", type(exc).__name__)
    return dict(
        status="G522_REVIEW" if warnings else "G522_INPUTS_CHECKED",
        declared_model=args.name,
        declared_revision=args.revision,
        declared_deployment=deployment,
        metadata=info,
        required_context=MAX_CONTEXT,
        record_hits=hits,
        cases_checked=len(SEEDS) * len(LENGTHS) if hits else 0,
        warnings=warnings,
        inference_run=False,
        pcp_validated=False,
    )


def positive(value):
    n = int(value)
    if n <= 0:
        raise argparse.ArgumentTypeError("Expected a positive count")
    return n


def parse(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True, type=Path, help="Local checkpoint directory, never exported")
    p.add_argument("--name", required=True, help="Public model name, e.g. GLM-5.2 or DeepSeek-V4-Flash")
    p.add_argument("--revision", help="Public weight revision, not a path")
    p.add_argument("--precision", help="Deployment precision or quantization label")
    p.add_argument("--kv-dtype", help="KV cache dtype in the target deployment")
    p.add_argument("--npu", help="Public hardware model label")
    for key in ("tp", "pp", "dp", "d-cards"):
        p.add_argument(f"--{key}", type=positive)
    p.add_argument("--ep", choices=("on", "off"), help="Expert parallelism in the target deployment")
    p.add_argument("--out", type=Path, default=Path("pcp-live-g522-run1-target.json"))
    a = p.parse_args(argv)
    if not re.fullmatch(
        r"(DeepSeek[-_ ]?V(?:[4-9]|[1-9]\d+)|GLM[-_ ]?(?:5\.(?:[2-9]|[1-9]\d+)|[6-9]|[1-9]\d+))"
        r"(?:[. _-][A-Za-z0-9]+)*",
        a.name,
        re.IGNORECASE | re.ASCII,
    ):
        p.error("--name must specify a DeepSeek V4+ or GLM-5.2+ release")
    for field in (a.revision, a.precision, a.kv_dtype, a.npu):
        if field is not None and not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.+-]{0,95}", field):
            p.error("Use public labels without paths")
    return a


def main(argv=None):
    args = parse(argv)
    result = check(args)
    with args.out.open("x", encoding="utf-8") as output:
        json.dump(result, output, indent=2, allow_nan=False)
        output.write("\n")
    print(result["status"], args.out)
    if result["warnings"]:
        print(", ".join(result["warnings"]))
    print("CPU metadata and tokenizer check only. No model inference or PCP execution.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
