# SPDX-License-Identifier: Apache-2.0
"""Exercise ReplaySSM SD with cache resets and reusable GDN checkpoints."""

import argparse
import json
from pathlib import Path
from urllib.request import Request, urlopen

from transformers import AutoTokenizer


def post(base, route, body=None):
    payload = json.dumps(body).encode() if body is not None else b""
    request = Request(base + route, payload, {"Content-Type": "application/json"}, method="POST")
    with urlopen(request, timeout=180) as response:
        return json.load(response)


def reset(base):
    result = post(base, "/reset_prefix_cache")
    if result.get("success") is not True:
        raise RuntimeError(f"Prefix cache reset failed: {result}")


def generate(args, ids, output_length):
    result = post(
        args.url,
        "/v1/completions",
        {
            "model": args.served_model,
            "prompt": ids,
            "temperature": 0,
            "max_tokens": output_length,
            "ignore_eos": True,
            "return_token_ids": True,
        },
    )
    usage = result["usage"]
    ids_out = result["choices"][0]["token_ids"]
    if usage["prompt_tokens"] != len(ids) or len(ids_out) != output_length:
        raise RuntimeError(f"Unexpected usage: {usage}")
    details = usage.get("prompt_tokens_details") or {}
    return ids_out, details.get("cached_tokens", 0)


def compare(name, cold, warm, expected_hit):
    cold_ids, cold_hits = cold
    warm_ids, warm_hits = warm
    first_difference = next((i for i, pair in enumerate(zip(cold_ids, warm_ids)) if pair[0] != pair[1]), None)
    return {
        "case": name,
        "cold_hit_tokens": cold_hits,
        "warm_hit_tokens": warm_hits,
        "expected_minimum_hit_tokens": expected_hit,
        "first_token_divergence": first_difference,
        "passed": cold_hits == 0 and warm_hits >= expected_hit and first_difference is None,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:18098")
    parser.add_argument("--model", required=True)
    parser.add_argument("--served-model", required=True)
    parser.add_argument("--prompt-file", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--block-size", type=int, required=True)
    parser.add_argument("--input-length", type=int, default=4000)
    parser.add_argument("--prefix-blocks", type=int, default=6)
    args = parser.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    tokens = tokenizer.encode(args.prompt_file.read_text())
    if not tokens:
        parser.error("prompt file must contain text")
    boundary = (args.input_length // args.block_size + 1) * args.block_size
    prefix = args.prefix_blocks * args.block_size
    if not 1 <= prefix < args.input_length:
        parser.error("prefix must be shorter than the regular input")
    tokens = (tokens * (1 + (boundary + 2) // len(tokens)))[: boundary + 2]
    regular = tokens[: args.input_length]

    reset(args.url)
    cold = generate(args, regular, 24)
    reset(args.url)
    # Leave a one-token suffix so the align scheduler materializes the full
    # shared block during the producer's prefill rather than recomputing it.
    warm_seed = tokens[:prefix] + [tokens[prefix + 1]]
    if warm_seed[-1] == tokens[prefix]:
        warm_seed[-1] = (warm_seed[-1] + 1) % tokenizer.vocab_size
    generate(args, warm_seed, 1)
    warm = generate(args, regular, 24)
    rows = [compare("prefill_prefix_then_decode", cold, warm, prefix)]

    for offset in (1, 3):
        reset(args.url)
        producer_prompt = tokens[: boundary - offset]
        generated, _ = generate(args, producer_prompt, 24)
        # The prefix ends inside the producer's decode. The consumer needs
        # the SSM snapshot only up through that exact accepted boundary.
        consumer_prompt = producer_prompt + generated[:offset] + [tokens[boundary]]
        warm = generate(args, consumer_prompt, 16)
        reset(args.url)
        cold = generate(args, consumer_prompt, 16)
        rows.append(compare(f"reuse_boundary_from_decode_offset_{offset}", cold, warm, boundary))

    report = {"status": "PASSED" if all(row["passed"] for row in rows) else "FAILED", "cases": rows}
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report), flush=True)
    return 0 if report["status"] == "PASSED" else 1


if __name__ == "__main__":
    raise SystemExit(main())
