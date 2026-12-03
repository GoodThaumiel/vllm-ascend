# SPDX-License-Identifier: Apache-2.0
"""Compare sharded stable routing maps with separate inverse scatter."""

import argparse
import json
import math
import statistics
from pathlib import Path

import torch
import torch_npu  # Registers the NPU backend.


EXPERTS = 256
TOP_K = 8


def measure(callback, warmup, iterations):
    for _ in range(warmup):
        callback()
    torch.npu.synchronize()
    begin, end = (torch.npu.Event(enable_timing=True) for _ in range(2))
    samples = []
    for _ in range(iterations):
        begin.record()
        callback()
        end.record()
        end.synchronize()
        samples.append(begin.elapsed_time(end))
    return {"p50_ms": statistics.median(samples), "p90_ms": sorted(samples)[math.ceil(0.9 * iterations) - 1]}


def make_ids(tokens, kind):
    if kind == "all_one":
        return torch.zeros(tokens, TOP_K, dtype=torch.int32)
    if kind == "random":
        generator = torch.Generator().manual_seed(1997 + tokens)
        return torch.randint(EXPERTS, (tokens, TOP_K), generator=generator, dtype=torch.int32)
    row = torch.arange(tokens)
    if kind == "skewed":
        row = row % 13
    return ((row[:, None] + 29 * torch.arange(TOP_K)) % EXPERTS).int()


def reference(ids):
    flattened = ids.flatten().long()
    valid = (flattened >= 0) & (flattened < EXPERTS)
    flattened = torch.where(valid, flattened, 0)
    order = torch.argsort(flattened, stable=True)
    return order.argsort().int(), flattened.bincount(minlength=EXPERTS).cumsum(0).int(), (order // TOP_K).int()


def reverse_and_invert(ids, expand, cores=0):
    reverse, groups, status = torch.ops.prefill_310p_route.stable_reverse(ids, cores)
    if expand:
        source = torch.arange(ids.shape[0], device=ids.device, dtype=torch.int32)
        source = source[:, None].expand(-1, TOP_K).reshape(-1)
    else:
        source = torch.arange(ids.numel(), device=ids.device, dtype=torch.int32) // TOP_K
    forward = torch.empty_like(source).scatter_(0, reverse.long(), source)
    return reverse, groups, status, forward


def check(result, expected, invalid=0):
    reverse, groups, status, forward = result
    for actual, reference_value in zip((reverse, groups, forward), expected, strict=True):
        torch.testing.assert_close(actual.cpu(), reference_value, atol=0, rtol=0)
    report = status.cpu()
    assert report[:, 0].sum().item() == invalid and torch.count_nonzero(report[:, 1:]).item() == 0


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--iterations", type=int, default=25)
    args = parser.parse_args()
    if args.warmup < 0 or args.iterations < 1:
        parser.error("require nonnegative warmup and at least one sample")
    torch.set_num_threads(1)
    device = torch.device(f"npu:{args.device}")
    torch.npu.set_device(device)
    torch.npu.set_compile_mode(jit_compile=False)
    torch.ops.load_library(str(args.library.resolve(strict=True)))
    maps = torch.ops.prefill_310p_route.stable_maps
    with args.output.open("w") as out:
        for tokens in (1, 127, 6144, 8191, 8192):
            for routing in ("balanced", "skewed", "random", "all_one"):
                cpu_ids = make_ids(tokens, routing)
                expected = reference(cpu_ids)
                ids = cpu_ids.to(device)
                check(maps(ids, 4), expected)
                methods = {
                    "current": lambda: reverse_and_invert(ids, False),
                    "expand": lambda: reverse_and_invert(ids, True),
                    "maps": lambda: maps(ids),
                }
                for call in methods.values():
                    check(call(), expected)
                results = {name: [] for name in methods}
                if tokens > 127:
                    for name in ("current", "expand", "maps", "maps", "expand", "current"):
                        results[name].append(measure(methods[name], args.warmup, args.iterations))
                line = {"tokens": tokens, "routing": routing, "bitwise": True, "results": results}
                print(json.dumps(line), file=out, flush=True)
                print(f"{tokens} {routing}: exact", flush=True)
        invalid_ids = make_ids(127, "random")
        invalid_ids[[0, 126], 2] = torch.tensor([-1, EXPERTS], dtype=torch.int32)
        check(maps(invalid_ids.to(device)), reference(invalid_ids), invalid=2)
        print(json.dumps({"case": "invalid expert IDs", "bitwise": True}), file=out, flush=True)
        full_ids = make_ids(8192, "random")
        reverse, groups, status, forward = maps(full_ids.to(device), 1)
        expected = reference(full_ids)
        assert forward is None
        check((reverse, groups, status, expected[-1]), expected)
        print(json.dumps({"case": "one core with oversized shard", "bitwise": True}), file=out, flush=True)


if __name__ == "__main__":
    main()
