# SPDX-License-Identifier: Apache-2.0
"""Exercise an already running vllm serve instance and save SD evidence."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import statistics
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


def get_text(base: str, path: str, timeout: float = 10) -> str:
    with urlopen(base + path, timeout=timeout) as response:  # noqa: S310 - explicitly supplied local vllm server
        return response.read().decode("utf-8")


def run_request(
    base: str, model: str, prompt: str, max_tokens: int, seed: int, timeout: float, logprobs: int = 0
) -> dict:
    body = {
        "model": model,
        "prompt": prompt,
        "temperature": 0,
        "seed": seed,
        "max_tokens": max_tokens,
        "ignore_eos": True,
        "return_token_ids": True,
        "stream": False,
    }
    if logprobs:
        body["logprobs"] = logprobs
    payload = json.dumps(body).encode()
    request = Request(base + "/v1/completions", data=payload, headers={"Content-Type": "application/json"})
    started = time.monotonic()
    try:
        with urlopen(request, timeout=timeout) as response:  # noqa: S310 - explicitly supplied local vllm server
            result = json.load(response)
        choice = result["choices"][0]
        ids = choice.get("token_ids")
        usage = result.get("usage", {})
        prompt_details = usage.get("prompt_tokens_details") or {}
        if not isinstance(ids, list) or not ids:
            raise ValueError("completion lacks nonempty token_ids")
        if usage.get("completion_tokens") != len(ids):
            raise ValueError("completion token count differs from token_ids")
        row = {
            "status": "PASSED",
            "latency_s": round(time.monotonic() - started, 3),
            "token_ids": ids,
            "text": choice.get("text", ""),
            "usage": usage,
            "cached_tokens": prompt_details.get("cached_tokens"),
        }
        if logprobs:
            row["logprobs"] = choice.get("logprobs")
        return row
    except (HTTPError, URLError, TimeoutError, ValueError, KeyError, IndexError) as exc:
        return {"status": "FAILED", "latency_s": round(time.monotonic() - started, 3), "error": str(exc)}


def metric_max(metrics: str, name: str) -> float | None:
    values = [
        float(match.group(1))
        for match in re.finditer(
            rf"^{re.escape(name)}(?:\{{[^\n]*\}})?[ \t]+([-+]?\d+(?:\.\d*)?(?:[eE][-+]?\d+)?)$",
            metrics,
            re.MULTILINE,
        )
    ]
    return max(values) if values else None


def waiting_count(metrics: str) -> float | None:
    return metric_max(metrics, "vllm:num_requests_waiting")


def latency_summary(results: list[dict]) -> dict[str, float | None]:
    latencies = sorted(row["latency_s"] for row in results if row.get("status") == "PASSED")
    if not latencies:
        return {"p50_s": None, "p90_s": None}
    return {
        "p50_s": round(statistics.median(latencies), 3),
        "p90_s": latencies[math.ceil(0.9 * len(latencies)) - 1],
    }


def top_logprob_margin(row: dict, index: int) -> float | None:
    entries = (row.get("logprobs") or {}).get("top_logprobs") or []
    if index >= len(entries) or not isinstance(entries[index], dict):
        return None
    values = sorted((value for value in entries[index].values() if isinstance(value, (int, float))), reverse=True)
    return round(values[0] - values[1], 6) if len(values) >= 2 else None


def first_divergence(native: dict, replay: dict) -> dict | None:
    old, new = native.get("token_ids") or [], replay.get("token_ids") or []
    index = next((i for i, (a, b) in enumerate(zip(old, new)) if a != b), min(len(old), len(new)))
    if index == len(old) == len(new):
        return None
    return {
        "index": index,
        "native_token_id": old[index] if index < len(old) else None,
        "replay_token_id": new[index] if index < len(new) else None,
        "native_top_logprob_margin": top_logprob_margin(native, index),
        "replay_top_logprob_margin": top_logprob_margin(replay, index),
    }


def read_prompt_jsonl(path: Path) -> list[str]:
    prompts = []
    for number, line in enumerate(path.read_text().splitlines(), start=1):
        if not line.strip():
            continue
        item = json.loads(line)
        prompt = item.get("prompt") if isinstance(item, dict) else None
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError(f"{path}:{number} must contain a nonempty prompt string")
        prompts.append(prompt)
    if not prompts:
        raise ValueError(f"{path} contains no prompts")
    return prompts


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:18083")
    parser.add_argument("--model", required=True)
    prompt_source = parser.add_mutually_exclusive_group(required=True)
    prompt_source.add_argument("--prompt-file", type=Path)
    prompt_source.add_argument("--prompts-jsonl", type=Path, help='One JSON object {"prompt": "..."} per line')
    parser.add_argument("--alternate-prompt-file", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--concurrency", type=int, default=1)
    parser.add_argument("--repetitions", type=int, default=2)
    parser.add_argument("--max-tokens", type=int, default=128)
    parser.add_argument("--timeout", type=float, default=600)
    parser.add_argument("--logprobs", type=int, default=0, help="Top candidates per token for numerical triage")
    parser.add_argument("--compare", type=Path, help="Baseline JSON from the same prompt and request count")
    parser.add_argument("--warmup-prompt-file", type=Path, help="Send one request before the measured workload")
    parser.add_argument("--warmup-max-tokens", type=int, default=16)
    parser.add_argument("--min-cached-tokens", type=int, help="Require this prefix hit length per measured request")
    args = parser.parse_args()
    if args.concurrency < 1 or args.repetitions < 1 or args.max_tokens < 1 or args.timeout <= 0 or args.logprobs < 0:
        parser.error("concurrency, repetitions, max-tokens and timeout must be positive")
    if args.output.exists():
        parser.error(f"output already exists: {args.output}")
    if args.warmup_max_tokens < 1 or (args.min_cached_tokens is not None and args.min_cached_tokens < 0):
        parser.error("warmup-max-tokens must be positive and min-cached-tokens must be nonnegative")
    if not args.url.startswith("http://127.0.0.1:") and not args.url.startswith("http://localhost:"):
        parser.error("only a local vllm serve URL is accepted")
    if args.prompts_jsonl is not None:
        if args.alternate_prompt_file is not None:
            parser.error("--alternate-prompt-file cannot be combined with --prompts-jsonl")
        try:
            prompts = read_prompt_jsonl(args.prompts_jsonl)
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            parser.error(str(exc))
    else:
        prompt = args.prompt_file.read_text()
        if not prompt.strip():
            parser.error("prompt file is empty")
        prompts = [prompt]
        if args.alternate_prompt_file is not None:
            alternate = args.alternate_prompt_file.read_text()
            if not alternate.strip():
                parser.error("alternate prompt file is empty")
            prompts.append(alternate)
    try:
        get_text(args.url, "/health")
        models = json.loads(get_text(args.url, "/v1/models"))
    except (HTTPError, URLError, TimeoutError, ValueError) as exc:
        parser.error(f"server is not ready: {exc}")
    if args.model not in {item.get("id") for item in models.get("data", [])}:
        parser.error(f"served model {args.model!r} is absent from /v1/models")

    warmup = None
    if args.warmup_prompt_file is not None:
        try:
            warmup_prompt = args.warmup_prompt_file.read_text()
        except OSError as exc:
            parser.error(str(exc))
        if not warmup_prompt.strip():
            parser.error("warmup prompt file is empty")
        warmup = run_request(args.url, args.model, warmup_prompt, args.warmup_max_tokens, 42, args.timeout)
        if warmup["status"] != "PASSED":
            parser.error(f"warmup request failed: {warmup['error']}")
        warmup = {key: warmup[key] for key in ("status", "latency_s", "usage")}

    stop_polling = threading.Event()
    samples: list[tuple[float | None, float | None, float | None]] = []

    def poll_scheduler() -> None:
        while not stop_polling.wait(0.25):
            try:
                metrics = get_text(args.url, "/metrics", timeout=5)
                samples.append(
                    (
                        waiting_count(metrics),
                        metric_max(metrics, "vllm:num_requests_running"),
                        metric_max(metrics, "vllm:kv_cache_usage_perc"),
                    )
                )
            except (HTTPError, URLError, TimeoutError):
                continue

    before = get_text(args.url, "/metrics")
    poller = threading.Thread(target=poll_scheduler, daemon=True)
    poller.start()
    results: list[dict] = [{} for _ in range(args.concurrency * args.repetitions)]
    started = time.monotonic()
    with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        futures = {
            pool.submit(
                run_request,
                args.url,
                args.model,
                prompts[i % len(prompts)],
                args.max_tokens,
                42,
                args.timeout,
                args.logprobs,
            ): i
            for i in range(len(results))
        }
        for future in as_completed(futures):
            results[futures[future]] = future.result()
    elapsed = time.monotonic() - started
    stop_polling.set()
    poller.join(timeout=6)
    after = get_text(args.url, "/metrics")

    mismatches = []
    divergences = []
    if args.compare is not None:
        baseline = json.loads(args.compare.read_text())
        expected = baseline.get("results", [])
        if len(expected) != len(results):
            parser.error("baseline request count differs")
        if baseline.get("prompt_sha256") is not None and baseline["prompt_sha256"] != [
            hashlib.sha256(value.encode()).hexdigest() for value in prompts
        ]:
            parser.error("baseline prompts differ")
        mismatches = [
            i for i, (old, new) in enumerate(zip(expected, results)) if old.get("token_ids") != new.get("token_ids")
        ]
        divergences = [{"request_index": i, **first_divergence(expected[i], results[i])} for i in mismatches]
    prefix_cache_misses = [
        i
        for i, row in enumerate(results)
        if args.min_cached_tokens is not None
        and (row.get("cached_tokens") is None or row["cached_tokens"] < args.min_cached_tokens)
    ]
    passed = all(row.get("status") == "PASSED" for row in results) and not mismatches and not prefix_cache_misses
    completion_tokens = sum(len(row["token_ids"]) for row in results if row.get("status") == "PASSED")
    running_while_waiting = [
        running for waiting, running, _ in samples if waiting is not None and waiting > 0 and running is not None
    ]
    report = {
        "status": "PASSED" if passed else "FAILED",
        "model": args.model,
        "concurrency": args.concurrency,
        "repetitions": args.repetitions,
        "max_tokens": args.max_tokens,
        "prompt_chars": [len(value) for value in prompts],
        "prompt_sha256": [hashlib.sha256(value.encode()).hexdigest() for value in prompts],
        "measured_elapsed_s": round(elapsed, 3),
        "completion_tokens": completion_tokens,
        "output_tokens_per_s": round(completion_tokens / elapsed, 3),
        "peak_waiting_requests": max((waiting for waiting, _, _ in samples if waiting is not None), default=None),
        "peak_running_requests": max((running for _, running, _ in samples if running is not None), default=None),
        "running_while_waiting_p50": statistics.median(running_while_waiting) if running_while_waiting else None,
        "peak_kv_cache_usage": max((usage for _, _, usage in samples if usage is not None), default=None),
        "latency": latency_summary(results),
        "mismatched_request_indices": mismatches,
        "first_divergences": divergences,
        "results": results,
    }
    if warmup is not None:
        report["warmup"] = warmup
    if args.min_cached_tokens is not None:
        report["min_cached_tokens"] = args.min_cached_tokens
        report["prefix_cache_misses"] = prefix_cache_misses
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    args.output.with_suffix(".metrics.before.txt").write_text(before)
    args.output.with_suffix(".metrics.after.txt").write_text(after)
    print(json.dumps({key: value for key, value in report.items() if key != "results"}, ensure_ascii=False))
    return 0 if report["status"] == "PASSED" else 1


if __name__ == "__main__":
    raise SystemExit(main())
