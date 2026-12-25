# SPDX-License-Identifier: Apache-2.0
"""A length-controlled serving workload from the GSM8K train and test sets."""

import argparse
import csv
import hashlib
import json
import os
import random
from decimal import Decimal
from pathlib import Path

import regex as re


def load(path, expected):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError(f"Unexpected dataset checksum for {path}")
    return [json.loads(line) for line in raw.splitlines()]


def last(text):
    num = re.findall(r"(?<![0-9])[-+]?\d+(?:\.\d+)?", text.replace(",", ""))
    return str(Decimal(num[-1]).normalize()) if num else None


def build(model, directory):
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model, trust_remote_code=True)
    train = load(directory / "train.jsonl", "17f347dc51477c50d4efb83959dbb7c56297aba886e5544ee2aaed3024813465")
    test = load(directory / "test.jsonl", "3730d312f6e3440559ace48831e51066acaca737f6eabec99bccb9e4b3c39d14")

    def msg(text):
        return [dict(role="user", content=text)]

    def length(text):
        return len(
            tok.apply_chat_template(
                msg(text), add_generation_prompt=True, tokenize=True, enable_thinking=False, return_dict=False
            )
        )

    head = (
        "Solve the final problem in the style of these worked examples. "
        "Show your calculation and finish with #### followed by the numeric answer.\n\n"
    )

    def fmt(t):
        return "Question: " + t["question"] + "\nAnswer: " + t["answer"] + "\n\n"

    examples = [fmt(t) for t in train]
    lengths = [len(tok.encode(t, add_special_tokens=False)) for t in examples]
    order = random.Random(20261225).sample(range(len(test)), 64)
    payload = {}
    for i, qid in enumerate(order):
        q = test[qid]
        end = "Question: " + q["question"] + "\nAnswer:"
        start = length(head + end)
        seq = random.Random(123400 + i).sample(range(len(train)), 500)
        # Different example prefixes across requests. Keep only whole examples.
        for size in [1024, 2048, 4096, 8192, 16384]:
            parts = [head]
            rem = size - start
            for j in seq:
                if lengths[j] <= rem:
                    parts.append(examples[j])
                    rem -= lengths[j]
                if rem < 40:
                    break
            prompt = "".join(parts) + end
            n = length(prompt)
            while n > size:
                parts.pop()
                prompt = "".join(parts) + end
                n = length(prompt)
            if not size * 0.87 <= n <= size:
                raise RuntimeError(f"Unexpected prompt length {n} for {i}, {size}")
            payload.setdefault(str(size), []).append(
                dict(qid=qid, prompt=msg(prompt), expected=last(q["answer"].split("####")[-1]), n=n)
            )
    return payload


def main():
    from replay import request, summarize, wave

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--port", type=int, default=18791)
    parser.add_argument("--reverse", action="store_true")
    args = parser.parse_args()
    if not args.model.is_absolute() or not (args.model / "config.json").is_file():
        parser.error("Specify an absolute local checkpoint path")
    os.umask(0o077)
    args.out.mkdir(parents=True, exist_ok=False)
    with request(args.port, "v1/models") as reply:
        if "perf35" not in {m["id"] for m in json.load(reply)["data"]}:
            raise RuntimeError("Unexpected test server")
    payload = build(args.model, args.directory)
    digest = hashlib.sha256(json.dumps(payload).encode()).hexdigest()
    (args.out / "input.sha256").write_text(digest + "\n")
    print("prompt SHA256", digest, flush=True)
    plan = [(size, c) for size in (4096, 1024, 2048, 8192, 16384) for c in (8, 1, 4, 16, 32, 64)]
    if args.reverse:
        plan.reverse()
    with (args.out / "measurements.jsonl").open("x") as raw, (args.out / "summary.csv").open("x") as table:
        writer = None
        for size, c in plan:
            w = wave(args.port, c, payload[str(size)])
            w["length"] = size
            print(json.dumps(w), file=raw, flush=True)
            row = dict(length=size, **summarize([w], c))
            row["input_tokens"] = sum(r["n"] for r in w["rows"]) / len(w["rows"])
            if writer is None:
                writer = csv.DictWriter(table, fieldnames=list(row))
                writer.writeheader()
            writer.writerow(row)
            table.flush()
            print(row, flush=True)


if __name__ == "__main__":
    main()
