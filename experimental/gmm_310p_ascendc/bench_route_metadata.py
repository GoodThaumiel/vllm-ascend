# SPDX-License-Identifier: Apache-2.0
"""Measure exact stable routing metadata on an Ascend 310P3."""

import argparse
import json
import math
import statistics
from functools import partial
from pathlib import Path

import torch
import torch_npu

EXPERTS = 256
TOP_K = 8
PAYLOAD_WIDTH = 32


def inputs(tokens, distribution, device):
    positions = torch.arange(tokens, dtype=torch.int32)
    if distribution == "random":
        logits = torch.rand((tokens, EXPERTS), generator=torch.Generator().manual_seed(47))
        ids = logits.topk(TOP_K).indices.to(torch.int32)
    elif distribution == "all_one":
        ids = torch.full((tokens, TOP_K), 83, dtype=torch.int32)
    else:
        if distribution == "skewed":
            positions %= 13
        ids = (positions[:, None] + 29 * torch.arange(TOP_K, dtype=torch.int32)) % EXPERTS
    return ids.contiguous().to(device)


def native(ids):
    dummy = torch.zeros((ids.shape[0], PAYLOAD_WIDTH), dtype=torch.float16, device=ids.device)
    _, reverse, groups, _ = torch_npu.npu_moe_init_routing_v2(
        dummy,
        ids,
        active_num=ids.numel(),
        expert_num=EXPERTS,
        drop_pad_mode=0,
        active_expert_range=[0, EXPERTS],
        quant_mode=-1,
        row_idx_type=0,
    )
    return reverse, groups


def measure(call, iterations):
    start, end = (torch.npu.Event(enable_timing=True) for _ in range(2))
    for _ in range(5):
        call()
    torch.npu.synchronize()
    times = []
    for _ in range(iterations):
        start.record()
        call()
        end.record()
        end.synchronize()
        times.append(start.elapsed_time(end))
    return {"p50_ms": statistics.median(times), "p90_ms": sorted(times)[math.ceil(0.9 * iterations) - 1]}


def run(ids, cores, iterations):
    variants = {"native": partial(native, ids)}
    expected_reverse, expected_groups = [t.cpu() for t in variants["native"]()]
    for core_count in cores:
        call = partial(torch.ops.prefill_310p_route.stable_reverse, ids, core_count)
        reverse, groups, status = [t.cpu() for t in call()]
        if not (
            torch.equal(reverse, expected_reverse) and torch.equal(groups, expected_groups)
            and status.count_nonzero().item() == 0
        ):
            raise AssertionError(f"routing metadata differs at {ids.shape[0]} tokens and {core_count} cores")
        variants[f"ascendc_{core_count}"] = call
    return {
        "status": "PASSED",
        "samples": [
            {key: measure(variants[key], iterations) for key in order}
            for order in (tuple(variants), tuple(reversed(variants)))
        ] if iterations else [],
    }


def invalid_case(device):
    ids = inputs(5, "all_one", "cpu")
    ids[0, 0], ids[-1, -1] = -1, EXPERTS
    reverse, groups, status = [t.cpu() for t in torch.ops.prefill_310p_route.stable_reverse(ids.to(device), 0)]
    expected = ids.flatten().clone()
    expected[(expected < 0) | (expected >= EXPERTS)] = 0
    order = torch.argsort(expected, stable=True)
    assert torch.equal(reverse.long(), torch.argsort(order)), (reverse, order)
    assert torch.equal(groups.long(), torch.bincount(expected.long(), minlength=EXPERTS).cumsum(0))
    assert status[:, 0].sum().item() == 2 and status[:, 1:].count_nonzero().item() == 0


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--tokens", nargs="+", type=int, default=(1, 127, 6144, 8192))
    parser.add_argument("--cores", nargs="+", type=int, default=(0, 4))
    parser.add_argument("--iterations", type=int, default=20)
    parser.add_argument("--device", type=int, default=0)
    args = parser.parse_args()
    if not 1 <= min(args.tokens) <= max(args.tokens) <= 8192 or args.iterations < 0 or min(args.cores) < 0:
        parser.error("expected 1–8192 tokens, nonnegative iteration count and core limits")
    torch.set_num_threads(1)
    device = torch.device(f"npu:{args.device}")
    torch.npu.set_device(device)
    torch.npu.set_compile_mode(jit_compile=False)
    torch.ops.load_library(str(args.library.resolve(strict=True)))
    with args.output.open("w", buffering=1) as log:
        print(json.dumps({"device": torch.npu.get_device_name(device), "iterations": args.iterations,
                          "torch": torch.__version__, "torch_npu": torch_npu.__version__}), file=log)
        invalid_case(device)
        for tokens in args.tokens:
            for distribution in ("balanced", "skewed", "random", "all_one"):
                ids = inputs(tokens, distribution, device)
                result = run(ids, args.cores, args.iterations)
                print(json.dumps({"tokens": tokens, "distribution": distribution, **result}), file=log)


if __name__ == "__main__":
    main()
