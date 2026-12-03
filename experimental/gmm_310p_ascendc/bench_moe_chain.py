# SPDX-License-Identifier: Apache-2.0
"""Measure the 310P3 routed MoE path with one independently loaded GMM2 library."""

import argparse
import hashlib
import json
import math
import statistics
import time
from functools import partial
from pathlib import Path
from unittest.mock import patch

import torch
import torch_npu

from experimental.gmm_310p_ascendc.smoke import native
from vllm_ascend._310p.fused_moe import grouped_topk_router
from vllm_ascend._310p.ops.prefill_gmm import EXPERTS, TOP_K, dispatch_prequantized, prefill_gmm_ops


def make_weights(n, k, device):
    weight = torch.empty((EXPERTS, n, k), dtype=torch.int8, device=device)
    for start in range(0, EXPERTS, 16):
        weight[start : start + 16].copy_(torch.randint(-16, 17, (16, n, k), dtype=torch.int8))
    scale = (0.002 + 0.015 * torch.rand(EXPERTS, n)).to(device)
    return torch_npu.npu_format_cast(weight, 29), scale


def measure(callback, warmup, repeats):
    for _ in range(warmup):
        callback()
    torch.npu.synchronize()
    begin, end = torch.npu.Event(enable_timing=True), torch.npu.Event(enable_timing=True)
    wall, device = [], []
    for _ in range(repeats):
        start = time.perf_counter()
        begin.record()
        callback()
        end.record()
        end.synchronize()
        wall.append((time.perf_counter() - start) * 1000)
        device.append(begin.elapsed_time(end))
    return {
        label: {"p50_ms": statistics.median(values), "p90_ms": sorted(values)[math.ceil(repeats * 0.9) - 1]}
        for label, values in (("wall", wall), ("device", device))
    }


def bench_case(rows, routing, weights, run_router, device, warmup, repeats):
    w1, w2 = weights
    x = torch.randn(rows, 2048, dtype=torch.float16).mul_(0.125).to(device)
    row = torch.arange(rows)
    if routing == "skewed":
        row = row % 13
    expert_ids = (row[:, None] + 29 * torch.arange(TOP_K)) % EXPERTS
    # Unique selected logits in descending order give a deterministic route.
    selected = torch.linspace(1, -1, TOP_K, dtype=torch.float16).expand(rows, -1)
    logits = torch.full((rows, EXPERTS), -8.0, dtype=torch.float16).scatter_(1, expert_ids, selected).to(device)
    ops = prefill_gmm_ops()

    def prepare():
        probs, ids = run_router(x, logits, torch.int32)
        q, token_scale, reverse_map, groups = dispatch_prequantized(x, ids)
        groups = groups.to(torch.int64)
        hidden = torch_npu.npu_swiglu(ops.gmm1(q, *w1, groups, token_scale))
        return hidden, groups, reverse_map, probs

    def combine(down, reverse_map, probs):
        return torch_npu.npu_moe_token_unpermute(down, reverse_map.abs(), probs=probs)

    def chain():
        hidden, groups, reverse_map, probs = prepare()
        return combine(ops.gmm2(hidden, *w2, groups), reverse_map, probs)

    hidden, groups, reverse_map, probs = prepare()
    _, observed_ids = run_router(x, logits, torch.int32)
    torch.testing.assert_close(observed_ids.cpu(), expert_ids.int(), atol=0, rtol=0)
    down = combine(ops.gmm2(hidden, *w2, groups), reverse_map, probs).cpu()
    expected = combine(native(hidden, *w2, groups), reverse_map, probs).cpu()
    if not bool(torch.isfinite(down).all()):
        raise AssertionError("MoE output contains nonfinite values")
    torch.testing.assert_close(down, expected, atol=0, rtol=0)
    output = hashlib.sha256(memoryview(down.contiguous().numpy()).cast("B")).hexdigest()
    del down, expected, reverse_map, probs

    gmm2_latency = measure(partial(ops.gmm2, hidden, *w2, groups), warmup, repeats)
    del hidden, groups
    return {
        "tokens": rows,
        "expanded_rows": rows * TOP_K,
        "routing": routing,
        "active_experts": int(torch.unique(expert_ids).numel()),
        "output_sha256": output,
        "gmm2": gmm2_latency,
        "moe_chain": measure(chain, warmup, repeats),
    }


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", required=True, type=Path)
    parser.add_argument("--rows", nargs="+", type=int, default=[6144, 8192])
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=25)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if any(not 1024 <= rows <= 8192 for rows in args.rows) or args.warmup < 0 or args.repeats < 1:
        parser.error("expect 1024–8192 tokens, nonnegative warmup, and positive repeats")
    library = args.library.resolve(strict=True)
    device = torch.device(f"npu:{args.device}")
    torch.set_num_threads(1)
    torch.manual_seed(310)
    torch.npu.set_device(device)
    torch.npu.set_compile_mode(jit_compile=False)
    torch.ops.load_library(str(library))
    router = grouped_topk_router.AscendGroupedTopKRouter310(TOP_K, EXPERTS, None, None)
    weights = (make_weights(512, 2048, device), make_weights(2048, 256, device))
    cases = []
    # Mirror the selected-softmax prefill path without initializing a model runner.
    with patch.object(grouped_topk_router, "_has_target_prefill", return_value=True):
        for rows in args.rows:
            for routing in ("balanced", "skewed"):
                result = bench_case(rows, routing, weights, router._compute_routing, device, args.warmup, args.repeats)
                print(json.dumps(result), flush=True)
                cases.append(result)
    report = {
        "device": torch.npu.get_device_name(device),
        "torch": torch.__version__,
        "torch_npu": torch_npu.__version__,
        "library": str(library),
        "warmup": args.warmup,
        "repeats": args.repeats,
        "cases": cases,
    }
    args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
