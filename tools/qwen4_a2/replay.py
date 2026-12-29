# SPDX-License-Identifier: Apache-2.0
"""Stream a local JSON array of chat conversations against the dedicated benchmark server."""

import argparse
import concurrent.futures
import csv
import hashlib
import json
import math
import os
import statistics
import threading
import time
import urllib.request
from pathlib import Path

LEVELS = (1, 4, 8, 16, 32)
MODEL = "perf35"


def request(port, route, payload=None):
    body = None if payload is None else json.dumps(payload, ensure_ascii=False).encode()
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/{route}", data=body, headers={"Content-Type": "application/json"}
    )
    return urllib.request.urlopen(req, timeout=600)


def metrics(port, minimum=0):
    for _ in range(180):
        counters = {}
        with request(port, "metrics") as response:
            for line in response.read().decode().splitlines():
                if not line.startswith("vllm:"):
                    continue
                name = line[5:].split("{")[0].split()[0]
                if name.endswith(("_total", "_sum")) or name in ("num_requests_running", "num_requests_waiting"):
                    counters[name] = counters.get(name, 0) + float(line.split()[-1])
        if (
            counters["num_requests_running"] == counters["num_requests_waiting"] == 0
            and counters.get("request_success_total", 0) >= minimum
        ):
            return counters
        time.sleep(0.1)
    raise RuntimeError("Service did not become idle")


def unique(pairs):
    if len(dict(pairs)) != len(pairs):
        raise ValueError("Duplicate JSON key")
    return dict(pairs)


def send(port, i, messages, barrier):
    math_case = isinstance(messages, dict)
    cap = 500 if math_case else 100 * (1 + i % 5)
    payload = dict(
        model=MODEL,
        messages=messages["prompt"] if math_case else messages,
        temperature=0,
        max_tokens=cap,
        stream=True,
        stream_options={"include_usage": True},
        chat_template_kwargs={"enable_thinking": False},
    )
    chunks = []
    times = []
    usage = None
    finish = None
    done = False
    if barrier:
        barrier.wait(timeout=60)
    start = time.perf_counter()
    with request(port, "v1/chat/completions", payload) as response:
        for line in response:
            if not line.startswith(b"data: "):
                continue
            if line.strip() == b"data: [DONE]":
                done = True
                break
            now = (time.perf_counter() - start) * 1000
            event = json.loads(line[6:])
            usage = event.get("usage") or usage
            for choice in event["choices"]:
                finish = choice.get("finish_reason") or finish
                delta = choice["delta"]
                if delta.get("reasoning") or delta.get("reasoning_content"):
                    raise RuntimeError("Unexpected thinking output")
                if delta.get("content"):
                    times.append(now)
                    chunks.append(delta["content"])
    end = time.perf_counter()
    text = "".join(chunks)
    if not done or not usage or finish not in ("stop", "length") or "<think>" in text or "</think>" in text:
        raise RuntimeError("Invalid completion stream")
    output = usage["completion_tokens"]
    valid = False
    intent = None
    try:
        obj = json.loads(text, object_pairs_hook=unique)
        valid = (
            isinstance(obj, dict)
            and set(obj) == {"思考", "意图"}
            and all(isinstance(v, str) and v.strip() for v in obj.values())
        )
        if valid and not math_case:
            intent = hashlib.sha256(obj["意图"].strip().encode()).hexdigest()
    except ValueError:
        pass
    if math_case:
        from gsm_wide import last

        if usage["prompt_tokens"] != messages["n"]:
            raise RuntimeError("GSM8K template mismatch")
        valid = last(text) == messages["expected"]
    return dict(
        qid=messages["qid"] if math_case else i,
        i=i,
        cap=cap,
        start=start,
        end=end,
        n=usage["prompt_tokens"],
        cached=(usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0),
        e2e=(end - start) * 1000,
        ttft=times[0] if times else None,
        tpot=(times[-1] - times[0]) / (output - 1) if len(times) > 1 and output > 1 else None,
        out=output,
        finish=finish,
        valid=valid,
        empty=not text.strip(),
        intent=intent,
        digest=hashlib.sha256(text.encode()).hexdigest(),
    )


def wave(port, c, data, *, count=None):
    metrics(port)
    with request(port, "reset_prefix_cache", {}) as response:
        if not json.load(response).get("success"):
            raise RuntimeError("Cache reset failed")
    before = metrics(port)
    if count is None:
        count = max(c, 4) if isinstance(data[0], dict) else min(c * 10, 320)
    if not c <= count <= len(data):
        raise ValueError("Need one input per scheduled request")
    barrier = threading.Barrier(c)
    with concurrent.futures.ThreadPoolExecutor(max_workers=c) as pool:
        rows = list(pool.map(lambda i: send(port, i, data[i], barrier if i < c else None), range(count)))
    after = metrics(port, before.get("request_success_total", 0) + len(rows))
    delta = {k: v - before.get(k, 0) for k, v in after.items()}
    if (
        delta["request_success_total"] != len(rows)
        or delta["prefix_cache_queries_total"] != sum(r["n"] for r in rows)
        or delta["prefix_cache_hits_total"] != sum(r["cached"] for r in rows)
        or delta["request_generation_tokens_sum"] != sum(r["out"] for r in rows)
    ):
        raise RuntimeError("Concurrent traffic or inconsistent token counters")
    return dict(c=c, d=delta, rows=rows, sec=max(r["end"] for r in rows) - min(r["start"] for r in rows))


def summarize(waves, c):
    records = [r for w in waves for r in w["rows"]]

    def total(key):
        return sum(w["d"][key] for w in waves)

    def mean(key):
        values = [r[key] for r in records if r[key] is not None]
        return statistics.mean(values) if values else None

    n = len(records)
    draft = total("spec_decode_num_draft_tokens_total")
    return dict(
        concurrency=c,
        n=n,
        pc=total("prefix_cache_hits_total") / total("prefix_cache_queries_total"),
        e2e_ms=mean("e2e"),
        p95_ms=sorted(r["e2e"] for r in records)[math.ceil(0.95 * n) - 1],
        output_tokens=mean("out"),
        ttft_ms=mean("ttft"),
        tpot_ms=mean("tpot"),
        queue_ms=total("request_queue_time_seconds_sum") * 1000 / n,
        prefill_ms=total("request_prefill_time_seconds_sum") * 1000 / n,
        decode_ms=total("request_decode_time_seconds_sum") * 1000 / n,
        tps=sum(r["out"] for r in records) / sum(w["sec"] for w in waves),
        mtp=total("spec_decode_num_accepted_tokens_total") / draft if draft else None,
        valid_stop=sum(r["valid"] and r["finish"] == "stop" for r in records) / n,
        empty=sum(r["empty"] for r in records),
        capped=sum(r["finish"] == "length" for r in records),
        preemptions=total("request_num_preemptions_sum"),
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("data", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--port", type=int, default=18791)
    parser.add_argument("--qr-v3", action="store_true", help="Use Query Rewrite C1/4/5/8/32 in both directions")
    parser.add_argument("--wide", action="store_true", help="Also test C64 with the first 320 requests")
    args = parser.parse_args()
    levels = (1, 4, 5, 8, 32) if args.qr_v3 else LEVELS
    if args.wide:
        levels = (*levels, 64)
    raw = args.data.read_bytes()
    data = json.loads(raw)
    if not isinstance(data, list) or len(data) < 320 or not all(isinstance(v, list) and v for v in data[:320]):
        parser.error("Expected at least 320 chat conversations in a flat.json array")
    os.umask(0o077)
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out / "input.sha256").write_text(hashlib.sha256(raw).hexdigest() + "\n")
    with request(args.port, "v1/models") as reply:
        if MODEL not in {m["id"] for m in json.load(reply)["data"]}:
            raise RuntimeError("Wrong test server")
    for c in (8, 64) if args.wide else (32,):
        warm = wave(args.port, c, data)
        print("warmup", summarize([warm], c), flush=True)
    waves = []
    with (args.out / "measurements.jsonl").open("x") as file:
        for sequence in (levels, levels[::-1]):
            for c in sequence:
                result = wave(args.port, c, data)
                print(json.dumps(result), file=file, flush=True)
                print(summarize([result], c), flush=True)
                waves.append(result)
    merged = summarize(waves, "all")
    with (args.out / "summary.csv").open("x") as file:
        writer = csv.DictWriter(file, fieldnames=merged)
        writer.writeheader()
        for c in levels:
            writer.writerow(summarize([w for w in waves if w["c"] == c], c))
        writer.writerow(merged)
    print(merged)


if __name__ == "__main__":
    main()
